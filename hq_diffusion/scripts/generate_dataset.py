
import sys
import hq_det.dataset
import numpy as np
import cv2
from tqdm import tqdm
import json

# target_class_id → prompt mapping
CLASS_PROMPTS = {
    2: ("defect of scratch", "划伤"),
    3: ("defect of machining anomaly", "加工异常"),
}

if __name__ == "__main__":
    input_path = "/root/autodl-tmp/sanyou/sanyouzhuanxiangjie"
    output_path = "/root/autodl-tmp/test"
    target_class_id = 2

    if target_class_id not in CLASS_PROMPTS:
        print(f"Error: unsupported class ID {target_class_id}. Supported: {list(CLASS_PROMPTS.keys())}")
        sys.exit(1)

    prompt, cn_name = CLASS_PROMPTS[target_class_id]
    print(f"Extracting class {target_class_id} ({cn_name}), prompt: {prompt}")

    det_dataset = hq_det.dataset.CocoDetection(
        input_path,
        f"{input_path}/_annotations.coco.json",
        transforms=None,
    )

    output_index = 0
    output_meta = []
    for i in tqdm(range(len(det_dataset))):
        data = det_dataset[i]
        img = data['img']
        img_np = np.array(img)
        bboxes = data['bboxes']
        labels = data['cls']
        img_id = data['image_id']

        for j in range(len(bboxes)):
            bbox = bboxes[j]
            label_id = int(labels[j])

            if label_id == target_class_id:
                box_width = bbox[2] - bbox[0]
                box_height = bbox[3] - bbox[1]
                size = max(box_width, box_height)
                large_box_x = max(0, int(bbox[0] + box_width / 2 - size / 2))
                large_box_y = max(0, int(bbox[1] + box_height / 2 - size / 2))
                large_box_w = min(size, img_np.shape[1] - large_box_x)
                large_box_h = min(size, img_np.shape[0] - large_box_y)

                pad = 20
                large_box_x = max(0, large_box_x - pad)
                large_box_y = max(0, large_box_y - pad)
                large_box_w = int(min(img_np.shape[1] - large_box_x, large_box_w + 2 * pad))
                large_box_h = int(min(img_np.shape[0] - large_box_y, large_box_h + 2 * pad))

                subimg = img_np[large_box_y:large_box_y+large_box_h, large_box_x:large_box_x+large_box_w, :]

                image_filename = f"{output_index:05d}_img.jpg"
                output_index += 1
                cv2.imwrite(f"{output_path}/{image_filename}", cv2.cvtColor(subimg, cv2.COLOR_RGB2BGR))

                output_meta.append({
                    "image": image_filename,
                    "text": prompt,
                })

    with open(f"{output_path}/metadata.jsonl", "w", encoding="utf-8") as f:
        for item in output_meta:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Done: extracted {output_index} images of class {target_class_id} ({cn_name})")