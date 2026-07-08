# 工业缺陷标注与生成工具

一个工业缺陷检测工具链，包含**缺陷标注桌面工具**和**基于 Stable Diffusion 3 的缺陷生成/训练流水线**。

## 功能

### 1. 缺陷标注工具
在工业产品图像上框选标记缺陷区域，支持19种预定义缺陷类型（划伤、磕碰伤、异物、气孔等），并可自定义添加类型。标注数据保存为 `mask_regions.json`。

- **Python 桌面版**：`mask_annotator.py`（基于 Tkinter）
- **浏览器版**：`图片框选工具.html`（双击即用，无需服务器）

### 2. HQ Diffusion 流水线（需 Linux + GPU）
- LoRA 微调：基于 Stable Diffusion 3 训练缺陷生成模型
- 级联缺陷生成：读取 `mask_regions.json`，在指定区域合成缺陷图像
- 质量评估：DreamSim + CLIPScore 评估生成效果

## 安装与运行

### 标注工具
```bash
pip install Pillow
python mask_annotator.py [图像文件夹路径]
```

### 训练/生成（Linux 服务器）
```bash
pip install torch diffusers transformers accelerate peft pillow opencv-python

# LoRA 训练
cd hq_diffusion/scripts && bash train.sh

# 缺陷生成
python test_masked_blended.py /path/to/sd3 /path/to/lora /path/to/images

# 评估
python eval_dreamsim_clip.py --input_model /path/to/sd3 --lora_path /path/to/lora
```

## 工作流程

1. **标注** → 用标注工具在缺陷图像上框选区域，导出 `mask_regions.json`
2. **训练** → 用缺陷数据集微调 SD3 LoRA 模型
3. **生成** → 在标注区域级联合成多样化缺陷变体
4. **评估** → DreamSim/CLIPScore 评估生成质量

## 缺陷类型

划伤、加工异常、磕碰伤、异物、渣孔、飞边毛刺、脏污、刀痕、振刀纹、黑皮、毛刺、点、FK02_R、气孔、断刀、叠码、烂牙、二维码破损、字符破损
