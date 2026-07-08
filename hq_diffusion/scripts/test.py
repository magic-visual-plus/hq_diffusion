import diffusers
import torch
from diffusers import StableDiffusion3InpaintPipeline
import sys
import os
import json
from diffusers.utils import load_image
from PIL import ImageDraw

CLASS_PROMPTS = {
    "scratch":
        "scratch defect on metal steering knuckle, linear scratch grooves, sharp gouged surface texture, "
        "bright cut marks exposing raw metal, subtle metallic sheen, close-up industrial inspection photo, "
        "shallow depth of field, low contrast, dim diffuse lighting, shadowed edges, directional scoring marks",

    "machining_anomaly":
        "machining anomaly on metal steering knuckle, irregular stripe-like black marks, uneven tool path residue, "
        "rough smeared surface texture, dark linear streaks, subtle machined metallic sheen, "
        "close-up industrial inspection photo, shallow depth of field, low contrast, "
        "dim diffuse lighting, shadowed edges, horizontal striations",
}

DEFECT_COLORS = {
    "scratch":            "blue",
    "machining_anomaly":  "red",
}

DEFECT_NAMES_CN = {
    "scratch":            "划伤",
    "machining_anomaly":  "加工异常",
}

NEG_PROMPT = (
    "multiple defects, blurry, deformed, colorful, watermark, text, "
    "out of bounds, changed background texture, overexposed, messy noise, "
    "extra holes, long thick scratches"
)

if __name__ == "__main__":
    input_model = sys.argv[1]
    lora_path = sys.argv[2]

    pipe = StableDiffusion3InpaintPipeline.from_pretrained(input_model, torch_dtype=torch.bfloat16)
    pipe.load_lora_weights(lora_path)
    pipe = pipe.to("cuda")

    # ---- 可配置参数 ----
    input_folder = sys.argv[3] if len(sys.argv) > 3 else r"/root/autodl-tmp/sy_bg"
    output_base = r"/root/autodl-tmp/masked_imgs_ROI"
    mask_file = os.path.join(input_folder, "mask_regions.json")

    # 每组生成多少张图片 (用于多样性)
    num_groups = 2
    images_per_group = 2

    # -------------------

    if not os.path.exists(mask_file):
        print(f"ERROR: 未找到 {mask_file}")
        print("请先使用图片框选工具.html 标注mask并保存为 mask_regions.json")
        sys.exit(1)

    with open(mask_file, "r", encoding="utf-8") as f:
        image_list = json.load(f)

    if len(image_list) == 0:
        print("ERROR: mask_regions.json 中没有标注数据")
        sys.exit(1)

    os.makedirs(output_base, exist_ok=True)

    for entry in image_list:
        image_name = entry["image"]
        masks = entry.get("masks", [])

        if len(masks) == 0:
            print(f"跳过 {image_name}: 没有mask")
            continue

        image_path = os.path.join(input_folder, image_name)
        if not os.path.exists(image_path):
            print(f"WARNING: {image_path} 不存在，跳过")
            continue

        init_image = load_image(image_path).convert("RGB")
        img_w, img_h = init_image.size
        img_prefix = os.path.splitext(image_name)[0]

        # 验证所有mask坐标在图片范围内
        valid_masks = []
        for m in masks:
            rx, ry, rw, rh = m["region"]
            defect = m["defect"]
            if defect not in CLASS_PROMPTS:
                print(f"WARNING: {image_name} 未知缺陷类型 '{defect}'，跳过该mask")
                continue
            if rx < 0 or ry < 0 or rx + rw > img_w or ry + rh > img_h:
                print(f"WARNING: {image_name} mask ({rx},{ry},{rw},{rh}) 超出图片范围 ({img_w}x{img_h})，跳过")
                continue
            valid_masks.append(m)
        masks = valid_masks

        if len(masks) == 0:
            print(f"跳过 {image_name}: 没有有效的mask")
            continue

        print(f"\nProcessing {image_name} ({img_w}x{img_h})")
        for i, m in enumerate(masks):
            rx, ry, rw, rh = m["region"]
            defect = m["defect"]
            name_cn = DEFECT_NAMES_CN.get(defect, defect)
            color = DEFECT_COLORS.get(defect, "white")
            print(f"  Mask {i+1}: ({rx},{ry}) {rw}x{rh} [{name_cn}]")

        for g in range(num_groups):
            for r in range(images_per_group):
                current_image = init_image

                for idx, m in enumerate(masks):
                    rx, ry, rw, rh = m["region"]
                    defect = m["defect"]
                    prompt = CLASS_PROMPTS[defect]

                    # 创建mask图像 (白色=inpaint区域)
                    mask_tensor = torch.zeros(img_h, img_w, 3)
                    mask_tensor[ry:ry + rh, rx:rx + rw, :] = 1.0
                    mask_image = diffusers.utils.numpy_to_pil(mask_tensor.numpy())[0]

                    result = pipe(
                        prompt=prompt,
                        negative_prompt=NEG_PROMPT,
                        image=current_image,
                        mask_image=mask_image,
                        padding_mask_crop=50,
                        num_images_per_prompt=1,
                        strength=0.5,
                    ).images

                    current_image = result[0]

                final_img = current_image
                out_name = f"{img_prefix}_group{g:02d}_{r:02d}.png"
                final_img.save(os.path.join(output_base, out_name))

                # 保存带标注的副本
                annotated = final_img.copy()
                draw = ImageDraw.Draw(annotated)
                for m in masks:
                    rx, ry, rw, rh = m["region"]
                    defect = m["defect"]
                    color = DEFECT_COLORS.get(defect, "white")
                    name_cn = DEFECT_NAMES_CN.get(defect, defect)
                    draw.rectangle([rx, ry, rx + rw, ry + rh], outline=color, width=3)
                    draw.text((rx, max(0, ry - 15)), name_cn, fill=color)
                annotated.save(os.path.join(output_base, f"{img_prefix}_group{g:02d}_{r:02d}_annotated.png"))

    total_masks = sum(len(entry.get("masks", [])) for entry in image_list)
    total = len(image_list) * num_groups * images_per_group
    print(f"\nDone: {len(image_list)} 张图片 × {num_groups} groups × {images_per_group} runs = {total} 张输出")
    print(f"总共 {total_masks} 个用户指定的mask")
