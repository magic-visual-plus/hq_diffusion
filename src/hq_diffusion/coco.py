"""Convert COCO detection/instance annotations to defect image-caption patches."""

import argparse
import json
import math
from pathlib import Path

from PIL import Image


def crop_box(bbox, width, height, expand=1.5, min_crop_size=32):
    """Expand to a square context crop, then clip/shift inside image bounds."""
    if len(bbox) != 4 or not all(math.isfinite(float(v)) for v in bbox):
        raise ValueError("bbox must contain four finite numbers: x, y, width, height")
    x, y, w, h = map(float, bbox)
    if w <= 0 or h <= 0:
        raise ValueError("bbox width and height must be positive")
    x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("bbox lies outside the image")
    side = max((x1 - x0) * expand, (y1 - y0) * expand, min_crop_size)
    crop_w, crop_h = min(width, math.ceil(side)), min(height, math.ceil(side))
    left = min(max(0, math.floor((x0 + x1 - crop_w) / 2)), width - crop_w)
    top = min(max(0, math.floor((y0 + y1 - crop_h) / 2)), height - crop_h)
    return left, top, left + crop_w, top + crop_h


def convert_coco(
    coco_json,
    image_dir,
    output_dir,
    *,
    category_ids=None,
    category_names=None,
    expand=1.5,
    min_crop_size=32,
    include_crowd=False,
    surface="metal surface",
    caption_template="industrial inspection image of {surface} with {category} defect",
    category_prompts=None,
):
    """One patch per annotation. Metadata is filename-keyed, not directory-order keyed."""
    if expand < 1 or min_crop_size < 1:
        raise ValueError("expand must be >=1 and min_crop_size must be positive")
    coco_json, image_dir, output_dir = Path(coco_json), Path(image_dir).resolve(), Path(output_dir)
    with coco_json.open(encoding="utf-8-sig") as handle:
        coco = json.load(handle)
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    images = {image["id"]: image for image in coco["images"]}
    if len(images) != len(coco["images"]) or len(categories) != len(coco["categories"]):
        raise ValueError("COCO image IDs and category IDs must be unique")
    selected = set(categories)
    if category_ids is not None:
        unknown = set(category_ids) - set(categories)
        if unknown:
            raise ValueError(f"Unknown category IDs: {sorted(unknown)}")
        selected &= set(category_ids)
    if category_names is not None:
        unknown = set(category_names) - set(categories.values())
        if unknown:
            raise ValueError(f"Unknown category names: {sorted(unknown)}")
        selected &= {cid for cid, name in categories.items() if name in category_names}
    if not selected:
        raise ValueError("No categories selected")
    category_prompts = category_prompts or {}
    prompts = {
        cid: category_prompts.get(categories[cid])
        or caption_template.format(
            category=categories[cid].replace("_", " "),
            category_id=cid,
            surface=surface,
        )
        for cid in selected
    }
    if not all(isinstance(prompt, str) and prompt.strip() for prompt in prompts.values()):
        raise ValueError("Category prompts must be nonempty strings")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty: {output_dir}")
    # Validate references before writing output; record invalid boxes in the report.
    pending = {}
    seen_ids = set()
    skipped = []
    for annotation in coco["annotations"]:
        ann_id = annotation["id"]
        if not isinstance(ann_id, int) or ann_id in seen_ids:
            raise ValueError(f"Annotation IDs must be unique integers: {ann_id}")
        seen_ids.add(ann_id)
        category_id, image_id = annotation["category_id"], annotation["image_id"]
        if category_id not in categories or image_id not in images:
            raise ValueError(f"Invalid image/category reference in annotation {ann_id}")
        if category_id not in selected or (annotation.get("iscrowd", 0) and not include_crowd):
            continue
        if "bbox" not in annotation:
            raise ValueError(
                f"Annotation {ann_id} has no bbox; segmentation-only COCO is not supported"
            )
        pending.setdefault(image_id, []).append(annotation)
    if not pending:
        raise ValueError("No annotations remain after category/crowd filtering")
    sources = {}
    for image_id in pending:
        source = (image_dir / images[image_id]["file_name"]).resolve()
        if not source.is_relative_to(image_dir) or not source.is_file():
            raise ValueError(f"Invalid/missing source image: {source}")
        sources[image_id] = source
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    counts = {str(cid): 0 for cid in sorted(selected)}
    with (output_dir / "metadata.jsonl").open("w", encoding="utf-8") as metadata:
        for image_id, annotations in pending.items():
            with Image.open(sources[image_id]) as source:
                # COCO boxes refer to stored pixels. Do not apply EXIF rotation here.
                image = source.convert("RGB")
                info = images[image_id]
                if image.size != (info["width"], info["height"]):
                    raise ValueError(f"COCO/image size mismatch for {sources[image_id]}")
                for annotation in annotations:
                    try:
                        box = crop_box(annotation["bbox"], *image.size, expand, min_crop_size)
                    except (ValueError, TypeError, OverflowError) as error:
                        skipped.append({"annotation_id": annotation["id"], "reason": str(error)})
                        continue
                    category_id = annotation["category_id"]
                    file_name = f"images/annotation_{annotation['id']}.png"
                    image.crop(box).save(output_dir / file_name)
                    record = {
                        "file_name": file_name,
                        "text": prompts[category_id],
                        "category_id": category_id,
                        "category": categories[category_id],
                        "source_image": info["file_name"],
                        "source_image_id": image_id,
                        "annotation_id": annotation["id"],
                        "bbox": annotation["bbox"],
                        "crop_box": list(box),
                    }
                    metadata.write(json.dumps(record, ensure_ascii=False) + "\n")
                    counts[str(category_id)] += 1
    report = {
        "patches": sum(counts.values()),
        "counts_by_category_id": counts,
        "skipped_invalid_boxes": skipped,
        "source_annotations": str(coco_json),
        "expand": expand,
        "min_crop_size": min_crop_size,
        "include_crowd": include_crowd,
    }
    (output_dir / "conversion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if not report["patches"]:
        raise ValueError("No valid patches produced; see conversion_report.json")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Extract COCO defect bboxes as SD3 training patches"
    )
    parser.add_argument("--coco_json", required=True, type=Path)
    parser.add_argument("--image_dir", type=Path)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--list_categories", action="store_true")
    parser.add_argument("--category_ids", nargs="+", type=int)
    parser.add_argument("--category_names", nargs="+")
    parser.add_argument("--expand", type=float, default=1.5)
    parser.add_argument("--min_crop_size", type=int, default=32)
    parser.add_argument("--include_crowd", action="store_true")
    parser.add_argument("--surface", default="metal surface")
    parser.add_argument(
        "--caption_template",
        default="industrial inspection image of {surface} with {category} defect",
    )
    parser.add_argument(
        "--category_prompts", type=Path, help="JSON mapping exact COCO category names to captions"
    )
    args = parser.parse_args(argv)
    if args.list_categories:
        from collections import Counter

        with args.coco_json.open(encoding="utf-8-sig") as handle:
            coco = json.load(handle)
        counts = Counter(a["category_id"] for a in coco["annotations"])
        for category in coco["categories"]:
            print(f"{category['id']}\t{category['name']}\t{counts[category['id']]}")
        return
    if not args.image_dir or not args.output_dir:
        parser.error("--image_dir and --output_dir are required for conversion")
    category_prompts = None
    if args.category_prompts:
        with args.category_prompts.open(encoding="utf-8-sig") as handle:
            category_prompts = json.load(handle)
        if not isinstance(category_prompts, dict):
            parser.error("--category_prompts must contain a JSON object")
    report = convert_coco(
        args.coco_json,
        args.image_dir,
        args.output_dir,
        category_ids=args.category_ids,
        category_names=args.category_names,
        expand=args.expand,
        min_crop_size=args.min_crop_size,
        include_crowd=args.include_crowd,
        surface=args.surface,
        caption_template=args.caption_template,
        category_prompts=category_prompts,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
