# SD3 LoRA 训练

在仓库根目录运行：

```bash
accelerate launch --config_file configs/accelerate_single_gpu.yaml training/lora/train_sd3_lora.py --config configs/lora.yaml
```

从 SD3 Medium 预训练权重开始，在 Transformer 的注意力层训练低秩适配器。基础 Transformer 权重、VAE 和三个文本编码器保持冻结。

最终导出为 `outputs/lora/lora/pytorch_lora_weights.safetensors`；推理还需要与训练一致的 SD3 基础模型。完整训练状态放在 `outputs/lora/checkpoint-N/`。为了可靠地恢复 optimizer 状态，当前 LoRA 训练断点也包含冻结的 Transformer 权重，因此断点比最终 LoRA 导出大很多。

`--rank` 默认 64，`--lora_dropout` 默认 0。完整参数说明见 `python training/lora/train_sd3_lora.py --help`。

两种训练入口位于各自目录，共用 `src/hq_diffusion/train.py` 的数据、Flow Matching、断点和导出逻辑；优化参数和导出方式由入口固定，full 入口不能设置 LoRA 参数。

训练后使用基础模型和 LoRA 做局部重绘：

```bash
python inference/inpaint.py --model /path/to/sd3-medium --lora outputs/lora/lora --image original.png --mask mask.png --prompt "a scratch on the metal surface" --output outputs/lora_inpaint.png --cpu_offload
```

白色蒙版区域修改，黑色区域保持不变。训练采用图像-caption 的标准 SD3 velocity Flow Matching，推理通过 inpainting pipeline 接收原图和 mask；LoRA 不能脱离基础模型独立使用。原始实验脚本已移出项目，不参与安装和打包。
