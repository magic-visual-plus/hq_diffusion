# SD3 Medium Defect Training

基于 Diffusers 的工业缺陷训练与局部重绘项目。保留两条训练流程，均从 **SD3 Medium 预训练权重**开始，不从随机初始化训练，不训练文本编码器。

| 流程 | 训练哪些参数 | 最终产物 | 使用方式 |
| --- | --- | --- | --- |
| LoRA | Transformer 的注意力 LoRA 参数 | `outputs/lora/lora/pytorch_lora_weights.safetensors` | 基础 SD3 Medium + LoRA，使用 inpainting |
| 全量微调 | Transformer 的全部参数 | `outputs/full/pipeline/` 完整模型目录 | UI 直接选择这个目录，无需另外提供基础模型 |

两者都冻结 VAE、CLIP-L、CLIP-G、T5-XXL。完整导出包含冻结的组件，是为了独立推理，不代表这些组件参与了训练。

## 目录

```text
training/
  lora/train_sd3_lora.py   # LoRA 训练入口
  full/train_sd3.py        # 全量训练入口
configs/                  # 两套训练配置与 Accelerate 配置
inference/inpaint.py      # 基础模型 + LoRA / 全量模型的局部重绘
tools/convert_coco.py     # COCO 缺陷裁剪与英文 caption
tools/test_studio_cpu.py  # 真实完整权重的 CPU 最小生成测试
tools/package_project.py # 源码打包，不包含环境、模型和数据
src/hq_diffusion/         # 数据、训练、模型加载、中文 UI
tests/                   # 离线训练、恢复、导出、局部重绘与 UI 测试
app.py                   # 本地 UI 启动入口
```

## 1. 安装与基础模型

建议 Python 3.10–3.12，实际 SD3 Medium 训练使用 NVIDIA GPU。先安装适合机器的 PyTorch，再运行：

```bash
python -m pip install -e ".[ui]"
```

配置默认使用 `stabilityai/stable-diffusion-3-medium-diffusers`。首次下载须有该模型的访问权限并完成 Hugging Face 登录；也可把配置里的 `pretrained_model_name_or_path` 改为本地完整 Diffusers 模型目录。

加载器能读取官方 Medium 的 tokenizer 词表，以及已有训练输出中的 `tokenizer.json`。训练导出统一保存 JSON 分词器，避免 UI 加载时缺少旧格式词表。

完整模型目录包含：

```text
model_index.json
transformer/  vae/  scheduler/
text_encoder/  text_encoder_2/  text_encoder_3/
tokenizer/     tokenizer_2/     tokenizer_3/
```

模型和数据不包含在源码包中，其许可与源代码许可分别适用。

## 2. COCO 数据转换

先查看实际类别名称：

```bash
python tools/convert_coco.py --coco_json /path/to/annotations.json --list_categories
```

提取每个缺陷框，并生成两种训练都能读取的 `metadata.jsonl`：

```bash
python tools/convert_coco.py --coco_json /path/to/annotations.json --image_dir /path/to/images --output_dir data/train --expand 1.5 --category_prompts examples/category_prompts.json
```

`examples/category_prompts.json` 的键必须改成你 COCO 中真实的类别名称，值为英文描述。纯英文类别也可省略 `--category_prompts`。输出是缺陷 bbox 周围的图像 patch，不是精确 segmentation mask；转换结果包含来源信息，便于追溯。

默认训练分辨率 256、文本最大长度 77。可在两套 YAML 中分别修改数据路径、输出路径、训练步数和分辨率。

## 3. LoRA 训练 → inpainting

```bash
accelerate launch --config_file configs/accelerate_single_gpu.yaml training/lora/train_sd3_lora.py --config configs/lora.yaml
```

训练后使用同一个基础 SD3 Medium 模型叠加 LoRA：

```bash
python inference/inpaint.py --model /path/to/sd3-medium --lora outputs/lora/lora --image /path/to/original.png --mask /path/to/mask.png --prompt "a scratch on the metal surface" --output outputs/lora_inpaint.png --cpu_offload
```

蒙版与原图尺寸相同：**白色为修改区域，黑色为保留区域**。输出保留原图尺寸，通过合成保证黑色区域的 RGB 像素不变，不覆盖原图。`--cpu_offload` 指 GPU 推理时按层从 CPU 卸载，不是 CPU 推理。

LoRA 在缺陷图像和 caption 上进行标准 SD3 Flow Matching 微调，推理时用原图与 mask 控制区域；不是另训一个增加 mask 输入通道的专用 inpainting 模型。LoRA 文件不能单独构成完整模型，仍需要基础权重。

## 4. 全量训练 → UI 可直接使用的模型

```bash
accelerate launch --config_file configs/accelerate_single_gpu.yaml training/full/train_sd3.py --config configs/full.yaml
```

交给 UI 的是 **`outputs/full/pipeline/` 整个目录**，不是 `checkpoint-N/`、不是只有 `transformer/`，也不是单个 Transformer 权重文件。

导出包含 Transformer、冻结的 VAE 和三个文本编码器、JSON tokenizer、scheduler 和 `model_index.json`。每个神经网络组件导出为单个 safetensors 文件，供现有 UI 的按层 CPU 加载器直接读取。

全量结果也可使用 `inference/inpaint.py`，把 `--model` 指向该目录并省略 `--lora`。

## 5. 本地 UI

```bash
python app.py
```

Windows 可双击 `安装界面依赖.bat`，完成后双击 `启动工作台.bat`。操作说明见 [工作台使用说明](工作台使用说明.md)。

UI 中选择全量导出的模型目录、图片文件夹，框选区域，输入缺陷名称。UI 保持完整模型入口；LoRA 走上述独立 inpainting 命令，不要把 LoRA 文件放进 UI 的完整模型输入框。

没有 CUDA 时，UI 自动使用按层读取的 CPU 测试模式，默认 256 / 5 步 / 强度 0.2 / 引导 1，实际只做 1 个去噪步骤。这用于验证执行流程，不用于判断缺陷质量。完整 SD3 权重已完成 CPU 最小生成实测，GPU 训练及生成效果仍需在实际设备和数据上验证。

## 6. 恢复训练与资源限制

训练命令末尾加 `--resume_from_checkpoint latest` 可恢复同一输出目录下的完整训练断点；配置必须与原训练匹配。输出目录非空又未指定恢复时会拒绝覆盖。

仅支持单设备及普通 DDP，不支持 DeepSpeed/FSDP。全量 Transformer 使用 FP32 主参数和 AdamW，所需显存明显高于 LoRA；CPU 文本编码减少显存占用，但需要大量系统内存。不要把微型模型的 CPU 训练测试理解为普通笔记本可以训练真实 SD3 Medium。

## 7. 检查与上传 GitHub

```bash
python -m pip install -e ".[dev,ui]"
ruff check src training tools inference tests app.py
pytest -q
python tools/package_project.py
```

上传 `dist/hq-sd3-training.zip` 解压后的项目内容即可。打包白名单只包含源码、文档、配置和测试，不包含环境、缓存、训练图像、模型、输出或桌面备份。

不要上传 `models/`、`data/`、`outputs/`、`.venv/`、`.env`、权重和训练断点。原始实验脚本、重复项目和旧标注工具已从维护项目中移出，不再参与安装和打包。

测试覆盖两种训练的梯度更新、文本编码器冻结、断点恢复一致性、LoRA 重载与 inpainting、全量导出后 UI 加载与生成、蒙版外像素保持。测试采用离线微型模型，不下载真实 SD3 权重。

## 参考与许可

- [Diffusers SD3](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/stable_diffusion_3)
- [Diffusers SD3 inpainting](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/stable_diffusion_3_inpaint)
- [Accelerate](https://huggingface.co/docs/accelerate/)

源代码采用 Apache-2.0，见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。
