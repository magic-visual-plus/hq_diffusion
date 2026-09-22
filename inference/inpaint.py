"""SD3 Medium + optional LoRA: edit a white mask, preserve all black-mask pixels."""

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps

from hq_diffusion.models import load_sd3_pipeline, resolve_pretrained_folder
from hq_diffusion.studio.engine import composite_result, read_image


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Medium base or full pipeline directory")
    parser.add_argument("--lora", type=Path, help="LoRA export directory or safetensors file")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path, help="White=edit; black=preserve")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative_prompt", default="")
    parser.add_argument("--output", type=Path, default=Path("outputs/inpaint.png"))
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--strength", type=float, default=0.8)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--cpu_offload", action="store_true")
    args = parser.parse_args(argv)
    if args.cpu_offload and args.device != "cuda":
        parser.error("--cpu_offload requires --device cuda")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment")
    if args.resolution < 16 or args.resolution % 16 or args.steps < 1:
        parser.error("resolution must be a positive multiple of 16; steps must be >=1")
    if not 0 < args.strength <= 1 or int(args.steps * args.strength) < 1:
        parser.error("strength must be in (0,1], with at least one effective step")
    if args.output.suffix.lower() != ".png":
        parser.error("Use a PNG output to preserve unmasked pixels losslessly")
    if args.output.resolve() in {args.image.resolve(), args.mask.resolve()}:
        parser.error("Output must not overwrite the source image or mask")
    original = read_image(args.image)
    with Image.open(args.mask) as source_mask:
        mask = (
            ImageOps.exif_transpose(source_mask).convert("L").point(lambda x: 255 if x > 127 else 0)
        )
    if mask.size != original.size or mask.getbbox() is None:
        parser.error("Mask must match image size and include a white edit region")
    dtype = torch.float32 if args.device == "cpu" else torch.bfloat16
    pipe = load_sd3_pipeline(resolve_pretrained_folder(args.model), dtype, inpaint=True)
    if args.lora:
        pipe.load_lora_weights(
            str(args.lora.parent if args.lora.is_file() else args.lora),
            weight_name=args.lora.name
            if args.lora.is_file()
            else "pytorch_lora_weights.safetensors",
            local_files_only=True,
        )
    if args.cpu_offload:
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.to(args.device)
    with torch.inference_mode():
        generated = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            image=original,
            mask_image=mask,
            padding_mask_crop=32,
            height=args.resolution,
            width=args.resolution,
            num_inference_steps=args.steps,
            strength=args.strength,
            guidance_scale=args.guidance_scale,
            max_sequence_length=77,
            generator=torch.Generator(device="cpu").manual_seed(args.seed),
        ).images[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    composite_result(original, generated, mask).save(args.output)
    print(f"Saved {args.output}")
    return args.output


if __name__ == "__main__":
    main()
