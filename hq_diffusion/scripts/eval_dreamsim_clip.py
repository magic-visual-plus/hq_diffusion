"""
SD3 Inpainting Evaluation: DreamSim + CLIPScore

Metrics:
  DreamSim min_dist   — perceptual distance to closest real defect (lower = more realistic)
  DreamSim mean_k_dist — mean distance to top-3 closest real defects (lower = better)
  CLIPScore           — prompt-image cosine similarity (higher = better prompt fidelity)

References:
  DreamSim [14]:  perceptual similarity network for realism evaluation
  CLIPScore [16]: CLIP-based prompt fidelity metric

Usage:
  python eval_dreamsim_clip.py \
    --input_model /path/to/sd3_model \
    --lora_path /path/to/lora \
    --dataset_path /path/to/coco_dataset \
    --target_class_ids 5,6 \
    --device cuda
"""
import os
import json
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import argparse
import random
from collections import defaultdict

import hq_det.dataset
from diffusers import StableDiffusion3InpaintPipeline
from transformers import CLIPModel, CLIPProcessor

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def compute_dreamsim_embeddings(images, model, preprocess, device, desc="Embeddings"):
    """Extract DreamSim feature embeddings for a list of PIL images."""
    model.eval()
    embeddings = []
    for img in tqdm(images, desc=desc, leave=False):
        t = preprocess(img).to(device)
        with torch.no_grad():
            emb = model.embed(t)
        embeddings.append(emb.cpu())
    return torch.cat(embeddings, dim=0)


def compute_dreamsim_metrics(syn_embeddings, real_embeddings, group_size=1):
    """
    Compute min_dist and mean_k_dist (k=3) for synthetic vs real embeddings.
    Excludes the real patch that corresponds to the same bbox (self-exclusion).

    syn_embeddings: (M, D) tensor — M = N * group_size (each real has group_size syn)
    real_embeddings: (N, D) tensor
    group_size: number of synthetic variants per real bbox

    Returns:
      min_dists: list of float, length M
      top3_mean_dists: list of float, length M
    """
    syn_emb = syn_embeddings / syn_embeddings.norm(dim=-1, keepdim=True)
    real_emb = real_embeddings / real_embeddings.norm(dim=-1, keepdim=True)

    # Cosine distance matrix: (M, N)
    cos_sim = syn_emb @ real_emb.T
    distances = (1.0 - cos_sim).cpu().numpy()

    # Mask self: for syn row i (from bbox group g = i // group_size), exclude real column g
    distances_masked = distances.copy()
    for i in range(distances_masked.shape[0]):
        g = i // group_size
        distances_masked[i, g] = np.inf

    all_min_dists = []
    all_top3_dists = []

    for i in range(distances_masked.shape[0]):
        sorted_dists = np.sort(distances_masked[i])
        all_min_dists.append(sorted_dists[0])
        all_top3_dists.append(np.mean(sorted_dists[:3]))

    return all_min_dists, all_top3_dists


# ============================================================
#  CLIPScore helpers
# ============================================================

def compute_clip_score(images, prompts, model, processor, device):
    """
    Compute CLIPScore: cosine similarity between CLIP image and text embeddings.

    Returns (mean_score, all_scores_list).
    """
    model.eval()
    similarities = []
    for img, prompt in tqdm(zip(images, prompts), desc="CLIPScore", total=len(images)):
        inputs = processor(
            text=[prompt], images=img, return_tensors="pt", padding=True
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            img_emb = outputs.image_embeds
            text_emb = outputs.text_embeds
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
            cos_sim = (img_emb * text_emb).sum(dim=-1).item()
        similarities.append(cos_sim)
    return float(np.mean(similarities)), [float(x) for x in similarities]



def create_mask_image(bbox, img_w, img_h, pad=5):
    """Create PIL mask: white = inpaint region, black = keep."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(img_w, x2 + pad)
    y2 = min(img_h, y2 + pad)
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return Image.fromarray(mask)


def make_sample_grids(real_patches_by_class, syn_patches_by_class,
                      min_dists_by_class, clip_syn_scores_by_class,
                      images_per_sample, output_dir):
    """
    Generate visual sample grids for each class.
    Row 1 (DreamSim):  real patch | best syn (min dist) | worst syn (max dist)
    Row 2 (CLIPScore): real patch | best syn (max score) | worst syn (min score)
    All patches already at 256x256.
    """
    for cid in sorted(real_patches_by_class.keys()):
        real_patches = real_patches_by_class[cid]
        syn_patches = syn_patches_by_class[cid]
        min_dists = min_dists_by_class.get(cid, [])
        clip_scores = clip_syn_scores_by_class.get(cid, [])

        if len(min_dists) == 0 or len(clip_scores) == 0:
            continue

        # --- DreamSim best/worst ---
        ds_best_i = int(np.argmin(min_dists))
        ds_worst_i = int(np.argmax(min_dists))
        ds_best_real = real_patches[ds_best_i // images_per_sample]

        # --- CLIPScore best/worst ---
        clip_best_i = int(np.argmax(clip_scores))
        clip_worst_i = int(np.argmin(clip_scores))
        clip_best_real = real_patches[clip_best_i // images_per_sample]

        fig, axes = plt.subplots(2, 3, figsize=(10, 7))

        # Row 1: DreamSim
        axes[0, 0].imshow(ds_best_real)
        axes[0, 0].set_title("Real Patch", fontsize=11); axes[0, 0].axis('off')
        axes[0, 1].imshow(syn_patches[ds_best_i])
        axes[0, 1].set_title(f"DreamSim BEST\nmin_dist={min_dists[ds_best_i]:.4f}", fontsize=11)
        axes[0, 1].axis('off')
        axes[0, 2].imshow(syn_patches[ds_worst_i])
        axes[0, 2].set_title(f"DreamSim WORST\nmin_dist={min_dists[ds_worst_i]:.4f}", fontsize=11)
        axes[0, 2].axis('off')

        # Row 2: CLIPScore
        axes[1, 0].imshow(clip_best_real)
        axes[1, 0].set_title("Real Patch", fontsize=11); axes[1, 0].axis('off')
        axes[1, 1].imshow(syn_patches[clip_best_i])
        axes[1, 1].set_title(f"CLIPScore BEST\nscore={clip_scores[clip_best_i]:.4f}", fontsize=11)
        axes[1, 1].axis('off')
        axes[1, 2].imshow(syn_patches[clip_worst_i])
        axes[1, 2].set_title(f"CLIPScore WORST\nscore={clip_scores[clip_worst_i]:.4f}", fontsize=11)
        axes[1, 2].axis('off')

        plt.suptitle(f"Class {cid} — Evaluation Samples", fontsize=14, y=1.01)
        plt.tight_layout()
        save_path = os.path.join(output_dir, f"class_{cid}_samples.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Sample grid saved: {save_path}")


# ============================================================
#  Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="SD3 Inpainting Evaluation: DreamSim + CLIPScore"
    )
    parser.add_argument("--input_model", type=str, required=True,
                        help="Path to base SD3 model (folder or single .safetensors)")
    parser.add_argument("--lora_path", type=str, required=True,
                        help="Path to trained LoRA weights")
    parser.add_argument("--dataset_path", type=str, required=True,
                        help="Path to COCO detection dataset folder")
    parser.add_argument("--output_dir", type=str, default="./eval_dreamsim_clip_results",
                        help="Where to save evaluation results")
    parser.add_argument("--target_class_ids", type=str, default="5,6",
                        help="Comma-separated class IDs to evaluate")
    parser.add_argument("--strength", type=float, default=0.4,
                        help="Inpainting strength (0-1)")
    parser.add_argument("--padding_mask_crop", type=int, default=30,
                        help="Padding mask crop for inpainting")
    parser.add_argument("--mask_pad", type=int, default=5,
                        help="Pixels to expand mask beyond bbox")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device: cuda / cpu")
    parser.add_argument("--dreamsim_cache_dir", type=str, default="./dreamsim_cache",
                        help="Cache directory for DreamSim model weights")
    parser.add_argument("--clip_model_name", type=str, default="openai/clip-vit-large-patch14",
                        help="CLIP model name or path")
    parser.add_argument("--max_samples_per_class", type=int, default=30,
                        help="Max evaluation samples (bboxes) per class (randomly sampled)")
    parser.add_argument("--images_per_sample", type=int, default=10,
                        help="Number of inpainting images generated per sampled bbox")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for sampling reproducibility")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    target_class_ids = [int(x.strip()) for x in args.target_class_ids.split(",")]

    # ================================================================
    #  Step 1 — Load models
    # ================================================================
    print("=" * 60)
    print("Step 1: Loading models")
    print("=" * 60)

    # ---- DreamSim ----
    print("Loading DreamSim...")
    from dreamsim import dreamsim
    ds_model, ds_preprocess = dreamsim(
        pretrained=True,
        cache_dir=args.dreamsim_cache_dir,
        device=args.device,
    )
    ds_model.eval()

    # ---- CLIP ----
    print(f"Loading CLIP ({args.clip_model_name})...")
    clip_model = CLIPModel.from_pretrained(args.clip_model_name).to(args.device)
    clip_processor = CLIPProcessor.from_pretrained(args.clip_model_name)
    clip_model.eval()

    # ---- Inpainting pipeline ----
    print("Loading inpainting pipeline...")
    pipe = StableDiffusion3InpaintPipeline.from_pretrained(
        args.input_model,
        torch_dtype=torch.float16,
    )
    pipe.load_lora_weights(args.lora_path)
    pipe = pipe.to(args.device)

    # ================================================================
    #  Step 2 — Load dataset
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 2: Loading dataset")
    print("=" * 60)

    det_dataset = hq_det.dataset.CocoDetection(
        args.dataset_path,
        f"{args.dataset_path}/_annotations.coco.json",
        transforms=None,
    )
    print(f"Dataset: {len(det_dataset)} images")

    # Class-specific prompts for CLIPScore evaluation
    CLASS_PROMPTS = {
        # Update these IDs to match your dataset's category mapping
        # 气孔=3, 划痕=6, 裂痕=8 (server dataset)
        3: "one circular pore defect, clear boundary, realistic industrial defect on galvanized steel surface",
        6: "one visible scratch defect, thin elongated groove, sharp edges, realistic industrial defect on galvanized steel surface",
        8: "one thin crack defect, linear fracture, sharp edges, realistic industrial defect on galvanized steel surface",
    }
    _FALLBACK_PROMPT = "one realistic surface defect on galvanized steel, industrial quality inspection"

    PATCH_SIZE = 256  # all defect patches resized to 256×256

    # ================================================================
    #  Step 3 — Collect candidates & random sample
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 3: Collect candidates & random sampling")
    print("=" * 60)

    # First pass: collect all eligible (image_idx, bbox_idx) per class
    candidates_by_class = defaultdict(list)
    for i in range(len(det_dataset)):
        data = det_dataset[i]
        labels = data['cls']
        for j, label in enumerate(labels):
            label_id = int(label)
            if label_id in target_class_ids:
                candidates_by_class[label_id].append((i, j))

    # Random sample with fixed seed
    rng = random.Random(args.seed)
    sampled = {}
    for cid in target_class_ids:
        pool = candidates_by_class[cid]
        n = min(args.max_samples_per_class, len(pool))
        sampled[cid] = set(rng.sample(pool, n))
        print(f"  Class {cid}: {len(pool)} total, sampled {n}")

    # ================================================================
    #  Step 4 — Inpainting generation (sampled only)
    # ================================================================
    real_patches_by_class = defaultdict(list)       # real defect patches -> DreamSim reference
    synthetic_patches_by_class = defaultdict(list)   # generated defect patches -> DreamSim query
    clip_data_by_class = defaultdict(lambda: {"syn_images": [], "real_images": [], "syn_prompts": [], "real_prompts": []})

    print("\n" + "=" * 60)
    print("Step 4: Inpainting generation")
    print("=" * 60)

    # Build a quick lookup: set of all sampled (i, j)
    all_sampled = set()
    for cid in target_class_ids:
        all_sampled.update(sampled[cid])

    total_samples = len(all_sampled)
    for i in tqdm(range(len(det_dataset)), desc="Generating", total=total_samples):
        data = det_dataset[i]
        # Handle both PIL Image and numpy array
        img_raw = data['img']
        if hasattr(img_raw, 'size') and not isinstance(img_raw.size, int):
            img_pil = img_raw
            img_np = np.array(img_pil)
            img_w, img_h = img_pil.size
        else:
            img_np = np.array(img_raw)
            img_h, img_w = img_np.shape[:2]
            img_pil = Image.fromarray(img_np)
        bboxes = data['bboxes']
        labels = data['cls']
        img_id = data['image_id']

        for j, bbox in enumerate(bboxes):
            if (i, j) not in all_sampled:
                continue
            label_id = int(labels[j])

            x1, y1, x2, y2 = [int(v) for v in bbox]

            # --- Collect real defect patch (256×256 centered on bbox) ---
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            half = PATCH_SIZE // 2
            x1_c = max(0, cx - half)
            y1_c = max(0, cy - half)
            x2_c = min(img_w, cx + half)
            y2_c = min(img_h, cy + half)
            patch_np = img_np[y1_c:y2_c, x1_c:x2_c, :]
            # Pad if crop is smaller than 256×256 (image boundary case)
            pad_t = half - (cy - y1_c)
            pad_l = half - (cx - x1_c)
            pad_b = half - (y2_c - cy)
            pad_r = half - (x2_c - cx)
            patch_np = np.pad(patch_np, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                              mode='constant', constant_values=0)
            real_patches_by_class[label_id].append(Image.fromarray(patch_np))

            # --- Generate multiple synthetic images per defect ---
            prompt = CLASS_PROMPTS.get(label_id, _FALLBACK_PROMPT)
            mask_image = create_mask_image(bbox, img_w, img_h, pad=args.mask_pad)

            for _ in range(args.images_per_sample):
                with torch.no_grad():
                    result = pipe(
                        prompt=prompt,
                        image=img_pil,
                        mask_image=mask_image,
                        padding_mask_crop=args.padding_mask_crop,
                        num_images_per_prompt=1,
                        strength=args.strength,
                    ).images

                syn_img = result[0]  # full synthetic image

                # --- Extract synthetic patch (256×256 centered on same bbox) ---
                syn_np = np.array(syn_img)
                syn_patch = syn_np[y1_c:y2_c, x1_c:x2_c, :]
                syn_patch = np.pad(syn_patch, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                                    mode='constant', constant_values=0)
                synthetic_patches_by_class[label_id].append(Image.fromarray(syn_patch))

                # --- Store for CLIPScore (syn + real baseline) ---
                clip_data_by_class[label_id]["syn_images"].append(syn_img)
                clip_data_by_class[label_id]["syn_prompts"].append(prompt)
                clip_data_by_class[label_id]["real_images"].append(img_pil)
                clip_data_by_class[label_id]["real_prompts"].append(prompt)

    # Print statistics
    print("\n--- Data statistics ---")
    for cid in target_class_ids:
        n_real = len(real_patches_by_class[cid])
        n_syn = len(synthetic_patches_by_class[cid])
        print(f"  Class {cid}: {n_real} real patches, {n_syn} synthetic patches")

    # ================================================================
    #  Step 5 — DreamSim evaluation
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 4: DreamSim evaluation")
    print("=" * 60)

    dreamsim_summary = {}
    dreamsim_details = {}
    ds_min_dists_by_class = {}     # for sample grid
    ds_top3_dists_by_class = {}    # for sample grid

    for cid in target_class_ids:
        real_imgs = real_patches_by_class[cid]
        syn_imgs = synthetic_patches_by_class[cid]

        if len(syn_imgs) == 0:
            print(f"  Class {cid}: no synthetic data, skipping")
            continue
        if len(real_imgs) == 0:
            print(f"  Class {cid}: no real reference data, skipping")
            continue

        # Precompute real embeddings
        print(f"  Class {cid}: computing real embeddings ({len(real_imgs)} images)...")
        real_emb = compute_dreamsim_embeddings(
            real_imgs, ds_model, ds_preprocess, args.device,
            desc=f"Real emb class {cid}"
        )

        # Compute synthetic embeddings
        print(f"  Class {cid}: computing synthetic embeddings ({len(syn_imgs)} images)...")
        syn_emb = compute_dreamsim_embeddings(
            syn_imgs, ds_model, ds_preprocess, args.device,
            desc=f"Syn emb class {cid}"
        )

        # Compute distance metrics
        print(f"  Class {cid}: computing distances...")
        min_dists, top3_dists = compute_dreamsim_metrics(syn_emb, real_emb, group_size=args.images_per_sample)
        ds_min_dists_by_class[cid] = min_dists
        ds_top3_dists_by_class[cid] = top3_dists

        dreamsim_summary[f"class_{cid}"] = {
            "num_real": len(real_imgs),
            "num_synthetic": len(syn_imgs),
            "min_dist_mean": round(float(np.mean(min_dists)), 6),
            "min_dist_std":  round(float(np.std(min_dists)), 6),
            "mean_k_dist_mean": round(float(np.mean(top3_dists)), 6),
            "mean_k_dist_std":  round(float(np.std(top3_dists)), 6),
        }
        dreamsim_details[f"class_{cid}"] = {
            "min_dists": [float(x) for x in min_dists],
            "top3_mean_dists": [float(x) for x in top3_dists],
        }
        print(f"    min_dist    = {np.mean(min_dists):.6f} +/- {np.std(min_dists):.6f}")
        print(f"    mean_3_dist = {np.mean(top3_dists):.6f} +/- {np.std(top3_dists):.6f}")

    # ================================================================
    #  Step 6 — CLIPScore evaluation (syn + real baseline)
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 6: CLIPScore evaluation (syn vs real baseline)")
    print("=" * 60)

    clip_summary = {}
    clip_details = {}
    clip_syn_scores_by_class = {}   # for sample grid

    for cid in target_class_ids:
        syn_images = clip_data_by_class[cid]["syn_images"]
        syn_prompts = clip_data_by_class[cid]["syn_prompts"]
        real_images = clip_data_by_class[cid]["real_images"]
        real_prompts = clip_data_by_class[cid]["real_prompts"]

        if len(syn_images) == 0:
            print(f"  Class {cid}: no data, skipping")
            continue

        # CLIPScore for synthetic (generated) images
        syn_mean, syn_scores = compute_clip_score(
            syn_images, syn_prompts, clip_model, clip_processor, args.device
        )

        # CLIPScore for real (original) images — the baseline
        real_mean, real_scores = compute_clip_score(
            real_images, real_prompts, clip_model, clip_processor, args.device
        )

        # Relative fidelity: syn / real (how close to baseline)
        rel_ratio = syn_mean / real_mean if real_mean > 0 else 0.0

        clip_summary[f"class_{cid}"] = {
            "count": len(syn_images),
            "clip_score_real_mean": round(real_mean, 6),
            "clip_score_real_std":  round(float(np.std(real_scores)), 6),
            "clip_score_syn_mean": round(syn_mean, 6),
            "clip_score_syn_std":  round(float(np.std(syn_scores)), 6),
            "relative_fidelity": round(rel_ratio, 6),
        }
        clip_details[f"class_{cid}"] = {
            "real_scores": [float(x) for x in real_scores],
            "syn_scores": [float(x) for x in syn_scores],
        }

        print(f"  Class {cid} (n={len(syn_images)}):")
        print(f"    CLIPScore_real   = {real_mean:.6f} +/- {np.std(real_scores):.6f}")
        print(f"    CLIPScore_syn    = {syn_mean:.6f} +/- {np.std(syn_scores):.6f}")
        print(f"    Relative fidelity = {rel_ratio:.4f} (syn/real)")

        clip_syn_scores_by_class[cid] = syn_scores

    # ================================================================
    #  Step 6.5 — Generate sample grids
    # ================================================================
    print("\n" + "=" * 60)
    print("Step 6.5: Generating sample grids")
    print("=" * 60)
    make_sample_grids(
        real_patches_by_class=real_patches_by_class,
        syn_patches_by_class=synthetic_patches_by_class,
        min_dists_by_class=ds_min_dists_by_class,
        clip_syn_scores_by_class=clip_syn_scores_by_class,
        images_per_sample=args.images_per_sample,
        output_dir=args.output_dir,
    )

    # ================================================================
    #  Step 7 — Save and report
    # ================================================================
    output = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "dreamsim": {
            "summary": dreamsim_summary,
            "details": dreamsim_details,
        },
        "clip_score": {
            "summary": clip_summary,
            "details": clip_details,
        },
    }

    output_path = os.path.join(args.output_dir, "eval_dreamsim_clip.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # ---- Print final summary ----
    print("\n" + "=" * 65)
    print("  FINAL SUMMARY: DreamSim + CLIPScore")
    print("=" * 65)

    print("\n--- DreamSim (perceptual realism, lower = better) ---")
    print(f"  {'Class':<8} {'#Real':<8} {'#Syn':<8} {'min_dist':<14} {'mean_3_dist':<14}")
    print(f"  {'-'*8} {'-'*8} {'-'*8} {'-'*14} {'-'*14}")
    for cid in target_class_ids:
        key = f"class_{cid}"
        if key in dreamsim_summary:
            s = dreamsim_summary[key]
            print(f"  class_{cid:<3} {s['num_real']:<8} {s['num_synthetic']:<8} "
                  f"{s['min_dist_mean']:<14.6f} {s['mean_k_dist_mean']:<14.6f}")

    print("\n--- CLIPScore (prompt fidelity, higher = better) ---")
    print(f"  {'Class':<8} {'Count':<8} {'Real':<10} {'Syn':<10} {'Syn/Real':<10}")
    print(f"  {'-'*8} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")
    for cid in target_class_ids:
        key = f"class_{cid}"
        if key in clip_summary:
            s = clip_summary[key]
            print(f"  class_{cid:<3} {s['count']:<8} {s['clip_score_real_mean']:<10.4f} "
                  f"{s['clip_score_syn_mean']:<10.4f} {s['relative_fidelity']:<10.4f}")

    print(f"\nFull results saved to: {output_path}")


if __name__ == "__main__":
    main()
