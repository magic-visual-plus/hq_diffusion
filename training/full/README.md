# SD3 全参数训练

在仓库根目录安装依赖后运行：

```bash
accelerate launch --config_file configs/accelerate_single_gpu.yaml training/full/train_sd3.py --config configs/full.yaml
```

这里的“全参数”指 SD3 MMDiT/Transformer 的全部参数参与优化。VAE、CLIP-L、CLIP-G、T5-XXL 永久冻结，文本编码在 `torch.no_grad()` 中执行，优化器只接收 Transformer 参数，没有 `--train_text_encoder` 开关。

这是基于 Diffusers 格式 SD3 预训练权重的全参数微调。不是从随机权重预训练整个 SD3；MMDiT 内部与文本 token 交互的参数属于 Transformer，仍会训练。

默认使用 FP32 可训练参数 + BF16 autocast；VAE 在 FP32 中编码。配置中的 CPU 文本编码能减少显存占用，但需要较多系统内存且较慢；有足够显存时可以传 `--text_encoder_device accelerator`。

最终 `outputs/full/pipeline/` 包含 Transformer、冻结的 VAE、三个冻结的文本编码器、JSON tokenizer 和 scheduler，可直接使用 `StableDiffusion3Pipeline.from_pretrained()`，也能直接交给 UI。每个组件导出为单个 safetensors，避免 UI CPU 加载时出现分片文件找不到的问题。保存文本编码器不代表训练它们。

交付时复制整个 `pipeline/`，在 UI 的“本地 SD3 权重”中选择该目录。不需要再提供基础 SD3 权重；不能只交付 `transformer/` 或训练断点。

每隔 `checkpointing_steps` 保存 Accelerate 训练状态到 `checkpoint-N/`，可用 `--resume_from_checkpoint latest` 恢复优化器、随机数、学习率和数据进度。推理 Pipeline 和训练断点是两种不同产物。

支持单卡和普通 DDP，不支持 DeepSpeed/FSDP 分片；DDP 的每张卡仍需容纳完整模型和优化器。真实 SD3 全参训练显著比 LoRA 耗显存，不能把小模型 CPU 测试理解为实际模型显存已验证。
