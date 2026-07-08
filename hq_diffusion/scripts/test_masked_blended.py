"""
级联缺陷生成 + 自动COCO标注。
- mask随机放置在ROI区域内（256x256正方形）
- 两阶段生成确保缺陷在mask正中心：先用小mask锁定中心，再用大mask融合
- 自动输出COCO格式标注文件
"""
import diffusers
import torch
from diffusers import StableDiffusion3InpaintPipeline
import sys
import os
import json
from diffusers.utils import load_image
import numpy as np
import random
from PIL import ImageDraw


def create_centered_mask_tensor(img_h, img_w, cx, cy, mask_size, center_size):
    """
    创建两阶段mask。
    返回 (small_mask, full_mask)：
    - small_mask: 仅中心 center_size×center_size 区域为1（强制缺陷在中心）
    - full_mask:  完整 mask_size×mask_size 区域为1（用于边缘融合）
    坐标均以 (cx, cy) 为中心。
    """
    half_full = mask_size // 2
    half_center = center_size // 2

    full_mask = torch.zeros(img_h, img_w, 3)
    small_mask = torch.zeros(img_h, img_w, 3)

    # 全尺寸mask边界
    fy0 = max(0, cy - half_full)
    fy1 = min(img_h, cy + half_full)
    fx0 = max(0, cx - half_full)
    fx1 = min(img_w, cx + half_full)

    # 中心小mask边界
    sy0 = max(0, cy - half_center)
    sy1 = min(img_h, cy + half_center)
    sx0 = max(0, cx - half_center)
    sx1 = min(img_w, cx + half_center)

    full_mask[fy0:fy1, fx0:fx1, :] = 1.0
    small_mask[sy0:sy1, sx0:sx1, :] = 1.0

    return small_mask, full_mask, (fx0, fy0, fx1, fy1, sx0, sy0, sx1, sy1)


if __name__ == "__main__":

    input_model = sys.argv[1]
    lora_path = sys.argv[2]

    pipe = StableDiffusion3InpaintPipeline.from_pretrained(input_model, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(lora_path)
    pipe = pipe.to("cuda")

    # ---- 可配置参数 ----
    input_folder = sys.argv[3] if len(sys.argv) > 3 else r"/root/autodl-tmp/test_ep"
    output_base = r"/root/autodl-tmp/masked_imgs_ROI"

    num_groups = 2
    images_per_group = 2

    # 每组包含的mask缺陷类型
    mask_defects = [
        ("pore",    "气孔",   "red"),
        ("pore",    "气孔",   "red"),
        ("scratch", "裂纹",   "blue"),
    ]

    CLASS_PROMPTS = {
        "pore":
            "one single black pore defect, circular cavity, clear boundary, realistic industrial defect",
        "scratch":
            "one single visible scratch defect, thin elongated groove, sharp edges, realistic industrial defect",
    }
    NEG_PROMPT = (
        "multiple defects, blurry, deformed, colorful, watermark, text, "
        "out of bounds, changed background texture, overexposed, messy noise, "
        "extra holes, long thick scratches"
    )

    # ---- 两阶段inpainting参数 ----
    MASK_SIZE = 256           # 外框mask尺寸（固定256×256）
    CENTER_SIZE = 64          # 中心强制mask尺寸（小mask锁定位）
    STAGE1_STRENGTH = 0.5     # 第一阶段：在中心生成缺陷
    STAGE2_STRENGTH = 0.15    # 第二阶段：融合256边框

    num_masks = len(mask_defects)

    # -------------------

    # 读取 regions.json
    with open(os.path.join(input_folder, "regions.json"), "r", encoding="utf-8") as f:
        image_list = json.load(f)

    # ---- COCO标注数据收集 ----
    coco_annotations = []
    coco_images = []
    annotation_id = 1
    image_id_counter = 1

    for entry in image_list:
        image_name = entry["image"]
        rx, ry, rw, rh = entry["region"]

        image_path = os.path.join(input_folder, image_name)
        init_image = load_image(image_path).convert("RGB")
        img_w, img_h = init_image.size

        os.makedirs(output_base, exist_ok=True)

        img_prefix = os.path.splitext(image_name)[0]

        print(f"Processing {image_name} (region: {rx},{ry} {rw}x{rh})")

        for g in range(num_groups):
            # 在ROI内随机生成mask中心点
            mask_centers = []
            for _ in range(num_masks):
                # mask中心在ROI内随机，保证256×256的mask不越界
                half = MASK_SIZE // 2
                cx = random.randint(rx + half, rx + rw - half)
                cy = random.randint(ry + half, ry + rh - half)
                mask_centers.append((cx, cy))

            for r in range(images_per_group):
                current_image = init_image
                coco_per_image = []  # 当前图像的所有标注

                for idx, (cx, cy) in enumerate(mask_centers):
                    defect_type, defect_name, color = mask_defects[idx]
                    prompt = CLASS_PROMPTS[defect_type]

                    # ---- 创建两阶段mask ----
                    small_mask, full_mask, (fx0, fy0, fx1, fy1, sx0, sy0, sx1, sy1) = \
                        create_centered_mask_tensor(img_h, img_w, cx, cy, MASK_SIZE, CENTER_SIZE)

                    small_mask_img = diffusers.utils.numpy_to_pil(small_mask.numpy())[0]
                    full_mask_img = diffusers.utils.numpy_to_pil(full_mask.numpy())[0]

                    # ---- 第一阶段：小mask强制在中心生成缺陷 ----
                    print(f"  [{defect_name}] Stage1: small mask at ({cx},{cy}) center_size={CENTER_SIZE}")
                    stage1_result = pipe(
                        prompt=prompt,
                        negative_prompt=NEG_PROMPT,
                        image=current_image,
                        mask_image=small_mask_img,
                        padding_mask_crop=50,
                        num_images_per_prompt=1,
                        strength=STAGE1_STRENGTH,
                    ).images

                    # ---- 第二阶段：256×256大mask低强度融合边缘 ----
                    print(f"  [{defect_name}] Stage2: full mask {MASK_SIZE}x{MASK_SIZE} blending")
                    stage2_result = pipe(
                        prompt=prompt,
                        negative_prompt=NEG_PROMPT,
                        image=stage1_result[0],
                        mask_image=full_mask_img,
                        padding_mask_crop=50,
                        num_images_per_prompt=1,
                        strength=STAGE2_STRENGTH,
                    ).images

                    current_image = stage2_result[0]

                    # ---- 记录COCO标注：mask中心即缺陷中心 ----
                    # bbox: 以mask中心为中点，宽度取CENTER_SIZE（第一阶段mask决定了缺陷范围）
                    coco_bbox_w = CENTER_SIZE
                    coco_bbox_h = CENTER_SIZE
                    coco_bbox_x = cx - coco_bbox_w // 2
                    coco_bbox_y = cy - coco_bbox_h // 2

                    coco_per_image.append({
                        "bbox": [coco_bbox_x, coco_bbox_y, coco_bbox_w, coco_bbox_h],
                        "category_name": defect_name,
                        "center": [cx, cy],
                    })

                # 保存最终图像
                final_img = current_image
                out_name = f"{img_prefix}_group{g:02d}_{r:02d}"
                final_img.save(os.path.join(output_base, f"{out_name}.png"))

                # 保存带mask框的副本
                annotated = final_img.copy()
                draw = ImageDraw.Draw(annotated)
                for k, (k_cx, k_cy) in enumerate(mask_centers):
                    _, defect_name, color = mask_defects[k]
                    half = MASK_SIZE // 2
                    draw.rectangle(
                        [k_cx - half, k_cy - half, k_cx + half, k_cy + half],
                        outline=color, width=3
                    )
                    draw.text((k_cx - half, max(0, k_cy - half - 15)), defect_name, fill=color)
                annotated.save(os.path.join(output_base, f"{out_name}_annotated.png"))

                # ---- 写入COCO标注 ----
                coco_images.append({
                    "id": image_id_counter,
                    "file_name": f"{out_name}.png",
                    "width": img_w,
                    "height": img_h,
                })
                for ann in coco_per_image:
                    coco_annotations.append({
                        "id": annotation_id,
                        "image_id": image_id_counter,
                        "category_name": ann["category_name"],
                        "bbox": ann["bbox"],
                        "area": ann["bbox"][2] * ann["bbox"][3],
                        "iscrowd": 0,
                    })
                    annotation_id += 1
                image_id_counter += 1

    # ---- 保存COCO格式标注文件 ----
    coco_categories = [
        {"id": 3, "name": "气孔", "supercategory": "defect"},
        {"id": 5, "name": "裂纹", "supercategory": "defect"},
    ]
    coco_output = {
        "images": coco_images,
        "annotations": coco_annotations,
        "categories": coco_categories,
    }
    coco_path = os.path.join(output_base, "_annotations.coco.json")
    with open(coco_path, "w", encoding="utf-8") as f:
        json.dump(coco_output, f, ensure_ascii=False, indent=2)

    total = len(image_list) * num_groups * images_per_group
    print(f"\nDone: {len(image_list)} backgrounds × {num_groups} groups × {images_per_group} runs = {total} images")
    print(f"COCO annotations saved to: {coco_path}")
    print(f"  Images: {len(coco_images)}, Annotations: {len(coco_annotations)}")
