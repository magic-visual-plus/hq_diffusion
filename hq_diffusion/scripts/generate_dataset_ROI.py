
import sys
import hq_det.dataset
import numpy as np
import cv2
from tqdm import tqdm
import json

PATCH_SIZE = 256
RANDOM_OFFSET = 0


def crop_roi_patch(img_np, bbox):
    H, W = img_np.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = int(x1)
    y1 = int(y1)
    x2 = int(x2)
    y2 = int(y2)

    defect_cx = (x1 + x2) // 2
    defect_cy = (y1 + y2) // 2

    cx = defect_cx
    cy = defect_cy

    half = PATCH_SIZE // 2

    crop_x0 = cx - half
    crop_y0 = cy - half

    crop_x1 = crop_x0 + PATCH_SIZE
    crop_y1 = crop_y0 + PATCH_SIZE

    if crop_x0 < 0:
        crop_x1 -= crop_x0
        crop_x0 = 0

    if crop_y0 < 0:
        crop_y1 -= crop_y0
        crop_y0 = 0

    if crop_x1 > W:
        crop_x0 -= (crop_x1 - W)
        crop_x1 = W

    if crop_y1 > H:
        crop_y0 -= (crop_y1 - H)
        crop_y1 = H

    crop_x0 = max(0, crop_x0)
    crop_y0 = max(0, crop_y0)
    patch = img_np[
        crop_y0:crop_y1,
        crop_x0:crop_x1,
        :
    ]
    return patch



CLASS_PROMPTS = {
    2: ("metal surface with scratch defect", "气孔"),
    3: ("metal surface with machining anomaly defect", "裂纹"),
}

if __name__ == "__main__":
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    target_class_ids = [int(x.strip()) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [6]

    for cid in target_class_ids:
        if cid not in CLASS_PROMPTS:
            print(f"Error: unsupported class ID {cid}. Supported: {list(CLASS_PROMPTS.keys())}")
            sys.exit(1)

    prompts_map = {cid: CLASS_PROMPTS[cid][0] for cid in target_class_ids}
    cn_names = [CLASS_PROMPTS[cid][1] for cid in target_class_ids]
    print(f"Extracting classes {target_class_ids} ({', '.join(cn_names)})")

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

            if label_id in target_class_ids:
                subimg = crop_roi_patch(img_np, bbox)

                image_filename = f"{output_index:05d}_img.jpg"
                output_index += 1
                cv2.imwrite(f"{output_path}/{image_filename}", cv2.cvtColor(subimg, cv2.COLOR_RGB2BGR))

                output_meta.append({
                    "image": image_filename,
                    "text": prompts_map[label_id],
                })

    with open(f"{output_path}/metadata.jsonl", "w", encoding="utf-8") as f:
        for item in output_meta:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Done: extracted {output_index} images of classes {target_class_ids} ({', '.join(cn_names)})")