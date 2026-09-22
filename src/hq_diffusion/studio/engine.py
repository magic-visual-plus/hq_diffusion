"""SD3 model loading, centered masks and lossless outside-mask compositing."""

import gc
import json
import math
import secrets
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from hq_diffusion.models import load_training_tokenizers

NEGATIVE_PROMPT = (
    "multiple defects, deformed object, changed background, text, watermark, "
    "cartoon, unrealistic colors, blurry, excessive damage"
)


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def centered_mask(size, region, ratio=0.45):
    if len(region) != 4 or not all(math.isfinite(float(v)) for v in region):
        raise ValueError("请先在图片上拖动鼠标画出一个矩形区域。")
    x, y, width, height = map(float, region)
    if (
        width < 8
        or height < 8
        or x < 0
        or y < 0
        or x + width > size[0] + 1
        or y + height > size[1] + 1
    ):
        raise ValueError("选框必须在图片内，宽和高至少为 8 像素。")
    if not 0.1 <= ratio <= 1.0:
        raise ValueError("中心缺陷范围必须为选框的 10%–100%。")
    left, top = round(x), round(y)
    right, bottom = min(size[0], round(x + width)), min(size[1], round(y + height))
    inner_w, inner_h = max(2, round((right - left) * ratio)), max(2, round((bottom - top) * ratio))
    cx, cy = (left + right) / 2, (top + bottom) / 2
    ix, iy = round(cx - inner_w / 2), round(cy - inner_h / 2)
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle((ix, iy, ix + inner_w - 1, iy + inner_h - 1), fill=255)
    return mask, (ix, iy, ix + inner_w, iy + inner_h)


def composite_result(original, generated, mask, feather=3):
    if original.size != generated.size or mask.size != original.size:
        raise ValueError("生成图尺寸不正确，已停止保存以免错位。")
    # Clip the soft edge to the hard mask: not a single pixel outside may change.
    alpha = (
        ImageChops.multiply(mask, mask.filter(ImageFilter.GaussianBlur(feather)))
        if feather
        else mask
    )
    return Image.composite(generated.convert("RGB"), original, alpha)


def resolve_model_folder(path):
    path = Path(path).expanduser().resolve()
    # Zip archives often introduce one or two identically named wrapper directories.
    for _ in range(4):
        if (path / "model_index.json").is_file():
            return path
        if not path.is_dir():
            break
        children = [
            child for child in path.iterdir() if child.is_dir() and not child.name.startswith(".")
        ]
        if len(children) != 1:
            break
        path = children[0]
    raise ValueError("没有找到 SD3 模型。请先解压 ZIP，再选择包含 model_index.json 的目录。")


class SD3Engine:
    def __init__(self):
        self.pipe = None
        self.model_info = None

    def unload(self):
        import torch

        self.pipe = None
        self.model_info = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, model_path, memory_mode, progress):
        import torch
        from diffusers import (
            AutoencoderKL,
            FlowMatchEulerDiscreteScheduler,
            SD3Transformer2DModel,
            StableDiffusion3InpaintPipeline,
        )
        from transformers import CLIPTextModelWithProjection, T5EncoderModel

        if not model_path.strip():
            raise ValueError("请先选择本地 SD3 模型文件夹。")
        path = Path(model_path).expanduser().resolve()
        if path.suffix.lower() == ".zip":
            raise ValueError("请先解压模型 ZIP，再选择解压后的文件夹。")
        if path.is_file():
            raise ValueError("请选择完整的 SD3 Medium 训练输出文件夹，不要选择单个权重文件。")
        path = resolve_model_folder(path)
        if memory_mode not in {"low", "balanced", "gpu", "cpu"}:
            raise ValueError("未知的显存模式。")
        if memory_mode != "cpu" and not torch.cuda.is_available():
            raise ValueError(
                "当前 Python 无法使用 CUDA。请安装 CUDA 版 PyTorch，或选择 CPU 模式（很慢）。"
            )
        if memory_mode == "cpu":
            torch.set_num_threads(4)
        dtype = (
            torch.float32
            if memory_mode == "cpu"
            else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        )
        progress("正在读取训练输出中的三个本地分词器…", 5)
        tokenizers = load_training_tokenizers(path)
        self.unload()
        # This export names slow tokenizer classes in model_index.json. Assemble
        # its known components directly instead of asking the pipeline to infer them.
        components = {}
        for index, (name, cls) in enumerate(
            (
                ("transformer", SD3Transformer2DModel),
                ("vae", AutoencoderKL),
                ("text_encoder", CLIPTextModelWithProjection),
                ("text_encoder_2", CLIPTextModelWithProjection),
                ("text_encoder_3", T5EncoderModel),
            )
        ):
            progress(f"正在读取 {name}（{index + 1}/5），请稍候…", 8 + index * 15)
            if memory_mode == "cpu":
                from hq_diffusion.studio.cpu import load_cpu_component

                components[name] = load_cpu_component(path / name, cls)
            else:
                components[name] = cls.from_pretrained(
                    str(path / name),
                    local_files_only=True,
                    torch_dtype=dtype,
                    low_cpu_mem_usage=True,
                )
        pipe = StableDiffusion3InpaintPipeline(
            **components,
            **tokenizers,
            scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
                str(path / "scheduler"),
                local_files_only=True,
            ),
        )
        progress("正在配置运行设备…", 90)
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()
        if memory_mode == "low":
            pipe.enable_sequential_cpu_offload()
        elif memory_mode == "balanced":
            pipe.enable_model_cpu_offload()
        elif memory_mode == "gpu":
            pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        self.model_info = {
            "path": str(path),
            "memory_mode": memory_mode,
            "dtype": str(dtype),
            "cpu_streaming": memory_mode == "cpu",
        }
        return self.model_info

    def generate(self, image_path, options, output_dir, progress, cancel):
        import torch

        if self.pipe is None:
            raise ValueError("请先加载 SD3 模型。")
        prompt = options.get("prompt", "").strip()
        if not prompt or len(prompt) > 2000:
            raise ValueError("请先翻译缺陷名称，或填写英文提示词（最多 2000 字符）。")
        steps, resolution = int(options.get("steps", 30)), int(options.get("resolution", 256))
        strength, guidance = (
            float(options.get("strength", 0.75)),
            float(options.get("guidance", 5.0)),
        )
        ratio = float(options.get("ratio", 0.45))
        if not 5 <= steps <= 100 or resolution not in {256, 512, 768, 1024}:
            raise ValueError("生成步数应为 5–100，分辨率应为 256、512、768 或 1024。")
        if not 0.1 <= strength <= 1 or not 1 <= guidance <= 15 or steps * strength < 1:
            raise ValueError("生成强度或提示词引导值不在有效范围内。")
        seed = int(options.get("seed", -1))
        if not -1 <= seed <= 2**32 - 1:
            raise ValueError("随机种子应为 -1 或 0–4294967295。")
        seed = secrets.randbelow(2**32) if seed == -1 else seed
        original = read_image(image_path)
        mask, inner_box = centered_mask(original.size, options.get("region", []), ratio)
        if cancel.is_set():
            raise InterruptedError("生成已取消。")
        progress("正在编码原图与提示词…", 5)

        def callback(pipe, index, timestep, kwargs):
            if cancel.is_set():
                raise InterruptedError("生成已取消，原图未修改。")
            total = max(1, pipe.num_timesteps)
            progress(f"正在生成缺陷：{index + 1} / {total}", 10 + 80 * (index + 1) / total)
            return kwargs

        # SD3 crops around the central mask and maps the result to original resolution.
        context = max(16, round(max(options["region"][2:]) * 0.4))
        with torch.inference_mode():
            generated = self.pipe(
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,
                image=original,
                mask_image=mask,
                padding_mask_crop=context,
                height=resolution,
                width=resolution,
                num_inference_steps=steps,
                strength=strength,
                guidance_scale=guidance,
                max_sequence_length=77,
                generator=torch.Generator(device="cpu").manual_seed(seed),
                callback_on_step_end=callback,
            ).images[0]
        if cancel.is_set():
            raise InterruptedError("生成已取消，原图未修改。")
        result = composite_result(
            original,
            generated,
            mask,
            feather=min(4, min(inner_box[2] - inner_box[0], inner_box[3] - inner_box[1]) / 8),
        )
        progress("正在保存生成图、蒙版和参数…", 95)
        output_dir = Path(output_dir).expanduser().resolve()
        folder = output_dir / (datetime.now().strftime("%Y%m%d_%H%M%S_") + secrets.token_hex(3))
        folder.mkdir(parents=True, exist_ok=False)
        result_path = folder / "result.png"
        result.save(result_path)
        mask.save(folder / "mask.png")
        metadata = {
            **options,
            "seed": seed,
            "source": str(Path(image_path).resolve()),
            "image_size": original.size,
            "mask_box": inner_box,
            "model": self.model_info,
            "note": "mask_box is the requested edit region, not a verified defect annotation",
        }
        (folder / "parameters.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {
            "path": str(result_path),
            "folder": str(folder),
            "seed": seed,
            "mask_box": inner_box,
        }
