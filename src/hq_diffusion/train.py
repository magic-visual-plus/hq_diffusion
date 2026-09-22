"""Shared data/Flow Matching loop for the separate full and LoRA entry points."""

import argparse
import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import yaml
from accelerate import Accelerator, DataLoaderConfiguration, DistributedType
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from diffusers import SD3Transformer2DModel, StableDiffusion3Pipeline
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from hq_diffusion.data import ImageCaptionDataset
from hq_diffusion.models import load_sd3_pipeline, resolve_pretrained_folder

LORA_TARGETS = [
    "attn.add_k_proj",
    "attn.add_q_proj",
    "attn.add_v_proj",
    "attn.to_add_out",
    "attn.to_k",
    "attn.to_out.0",
    "attn.to_q",
    "attn.to_v",
]


def parse_args(mode, argv=None):
    parser = argparse.ArgumentParser(description=f"SD3 {mode} training; text encoders/VAE frozen")
    parser.add_argument("--config", type=Path, help="YAML defaults; CLI arguments take precedence")
    parser.add_argument("--pretrained_model_name_or_path")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--instance_data_dir")
    parser.add_argument("--instance_prompt", default=None)
    parser.add_argument("--output_dir", default=f"outputs/{mode}")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--center_crop", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--random_flip", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--max_train_steps", type=int, default=1000)
    parser.add_argument("--learning_rate", type=float, default=5e-6 if mode == "full" else 1e-4)
    parser.add_argument("--adam_weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--lr_scheduler",
        choices=["constant", "constant_with_warmup", "linear", "cosine"],
        default="constant",
    )
    parser.add_argument("--lr_warmup_steps", type=int, default=0)
    parser.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument(
        "--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--text_encoder_device", choices=["cpu", "accelerator"], default="cpu")
    parser.add_argument("--max_sequence_length", type=int, default=77)
    parser.add_argument("--caption_dropout", type=float, default=0.1)
    parser.add_argument(
        "--weighting_scheme",
        choices=["logit_normal", "sigma_sqrt", "mode", "cosmap", "none"],
        default="logit_normal",
    )
    parser.add_argument("--logit_mean", type=float, default=0.0)
    parser.add_argument("--logit_std", type=float, default=1.0)
    parser.add_argument("--mode_scale", type=float, default=1.29)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument(
        "--resume_from_checkpoint", help="An Accelerate checkpoint directory or latest"
    )
    parser.add_argument("--dataloader_num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report_to", choices=["none", "tensorboard"], default="none")
    if mode == "lora":
        parser.add_argument("--rank", type=int, default=64)
        parser.add_argument("--lora_dropout", type=float, default=0.0)

    known, _ = parser.parse_known_args(argv)
    config_args = []
    if known.config:
        with known.config.open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        if not isinstance(config, dict):
            parser.error("YAML config must be a mapping")
        actions = {a.dest: a for a in parser._actions if a.dest not in {"help", "config"}}
        for key, value in config.items():
            if key not in actions:
                parser.error(f"Unknown {mode} config key: {key}")
            if value is None:
                continue
            if isinstance(actions[key], argparse.BooleanOptionalAction):
                if not isinstance(value, bool):
                    parser.error(f"{key} must be a YAML boolean")
                config_args.append(f"--{key}" if value else f"--no-{key}")
            else:
                config_args.extend([f"--{key}", str(value)])
    if argv is None:
        import sys

        argv = sys.argv[1:]
    args = parser.parse_args(config_args + list(argv))
    for key in ("pretrained_model_name_or_path", "instance_data_dir"):
        if not getattr(args, key):
            parser.error(f"--{key} is required (CLI or YAML)")
    for key in (
        "resolution",
        "train_batch_size",
        "gradient_accumulation_steps",
        "max_train_steps",
        "checkpointing_steps",
        "max_sequence_length",
    ):
        if getattr(args, key) <= 0:
            parser.error(f"{key} must be positive")
    if args.resolution % 16:
        parser.error("resolution must be a multiple of 16 for SD3")
    if args.max_sequence_length > 512 or not 0 <= args.caption_dropout <= 1:
        parser.error("max_sequence_length must be <=512; caption_dropout must be in [0, 1]")
    if args.learning_rate <= 0 or args.lr_warmup_steps < 0 or args.dataloader_num_workers < 0:
        parser.error("Invalid learning rate, warmup steps or worker count")
    if mode == "lora" and (args.rank <= 0 or not 0 <= args.lora_dropout < 1):
        parser.error("rank must be positive and lora_dropout must be in [0, 1)")
    return args


def configure_trainable(pipe, mode, rank=64, lora_dropout=0.0):
    """Never add text encoders or VAE to the optimizer, in either training mode."""
    for component in (pipe.vae, pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
        component.requires_grad_(False)
        component.eval()
    transformer = pipe.transformer
    if mode == "full":
        transformer.requires_grad_(True)
    elif mode == "lora":
        transformer.requires_grad_(False)
        transformer.add_adapter(
            LoraConfig(
                r=rank,
                lora_alpha=rank,
                lora_dropout=lora_dropout,
                init_lora_weights="gaussian",
                target_modules=LORA_TARGETS,
            )
        )
    else:
        raise ValueError(f"Unknown training mode: {mode}")
    # FP32 master parameters are required for reliable AMP optimizer updates.
    for parameter in transformer.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    transformer.train()
    return [p for p in transformer.parameters() if p.requires_grad]


def flow_matching_loss(model, latents, prompt_embeds, pooled_prompt_embeds, scheduler, args):
    noise = torch.randn_like(latents)
    density = compute_density_for_timestep_sampling(
        weighting_scheme=args.weighting_scheme,
        batch_size=latents.shape[0],
        logit_mean=args.logit_mean,
        logit_std=args.logit_std,
        mode_scale=args.mode_scale,
    )
    indices = (density * scheduler.config.num_train_timesteps).long()
    indices = indices.clamp(max=len(scheduler.timesteps) - 1)
    timesteps = scheduler.timesteps[indices].to(latents.device)
    sigma = scheduler.sigmas[indices].to(latents.device, latents.dtype).view(-1, 1, 1, 1)
    noisy_latents = (1.0 - sigma) * latents + sigma * noise
    prediction = model(
        hidden_states=noisy_latents,
        timestep=timesteps,
        encoder_hidden_states=prompt_embeds,
        pooled_projections=pooled_prompt_embeds,
        return_dict=False,
    )[0]
    weights = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigma)
    # SD3 velocity target, not an epsilon prediction or a decoded RGB loss.
    return (weights.float() * (prediction.float() - (noise - latents).float()).square()).mean()


@dataclass
class TrainingProgress:
    global_step: int = 0
    epoch: int = 0
    next_batch: int = 0

    def state_dict(self):
        return asdict(self)

    def load_state_dict(self, state):
        self.global_step = state["global_step"]
        self.epoch = state["epoch"]
        self.next_batch = state["next_batch"]


def resolve_checkpoint(output_dir, requested):
    if not requested:
        return None
    if requested == "latest":
        paths = [
            p
            for p in Path(output_dir).glob("checkpoint-*")
            if p.is_dir() and p.name.split("-")[-1].isdigit() and (p / "run_config.json").is_file()
        ]
        if not paths:
            raise ValueError(f"No completed checkpoints found under {output_dir}")
        return max(paths, key=lambda p: int(p.name.split("-")[-1]))
    path = Path(requested)
    if not path.is_dir():
        raise ValueError(f"Checkpoint does not exist: {path}")
    return path


def save_export(pipe, transformer, output_dir, mode):
    """Export inference weights, separate from resumable optimizer state."""
    output_dir = Path(output_dir)
    transformer.eval()
    if mode == "full":
        pipe.transformer = transformer
        # One safetensors per component, matching the UI's low-memory CPU loader.
        # The directory is standalone, including frozen encoders and JSON tokenizers.
        pipe.save_pretrained(
            output_dir / "pipeline", safe_serialization=True, max_shard_size="50GB"
        )
    else:
        state = {
            key: tensor.detach().float().cpu()
            for key, tensor in get_peft_model_state_dict(transformer).items()
        }
        StableDiffusion3Pipeline.save_lora_weights(
            output_dir / "lora", transformer_lora_layers=state
        )


def main(mode, argv=None):
    args = parse_args(mode, argv)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=None if args.report_to == "none" else args.report_to,
        project_dir=args.output_dir,
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=args.seed),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    if accelerator.distributed_type not in {
        DistributedType.NO,
        DistributedType.MULTI_GPU,
        DistributedType.MULTI_CPU,
    }:
        raise ValueError(
            "This trainer supports single device and DDP; use no DeepSpeed/FSDP config"
        )
    if accelerator.device.type != "cuda" and args.mixed_precision != "no":
        raise ValueError("For CPU training/tests use --mixed_precision no")
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    checkpoint = resolve_checkpoint(output_dir, args.resume_from_checkpoint)
    if checkpoint is None and output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("output_dir is not empty; resume a checkpoint or choose a new directory")
    run_config = {
        **vars(args),
        "config": str(args.config) if args.config else None,
        "mode": mode,
        "num_processes": accelerator.num_processes,
    }
    if checkpoint:
        with (checkpoint / "run_config.json").open(encoding="utf-8") as handle:
            previous = json.load(handle)
        # Resume in the same training setup; max_train_steps may be extended.
        ignored = {
            "config",
            "output_dir",
            "resume_from_checkpoint",
            "max_train_steps",
            "report_to",
            "checkpointing_steps",
        }
        changed = [
            key
            for key, value in run_config.items()
            if key not in ignored and previous.get(key) != value
        ]
        if changed:
            raise ValueError(f"Resume configuration differs: {', '.join(changed)}")
    dataset = ImageCaptionDataset(
        args.instance_data_dir,
        args.resolution,
        args.instance_prompt,
        args.center_crop,
        args.random_flip,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=args.dataloader_num_workers,
        pin_memory=accelerator.device.type == "cuda",
        generator=torch.Generator().manual_seed(args.seed),
    )
    frozen_dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
        args.mixed_precision
    ]
    # Full training loads the Transformer directly in FP32 (no FP16 round-trip).
    model_path = resolve_pretrained_folder(args.pretrained_model_name_or_path, args.revision)
    transformer = SD3Transformer2DModel.from_pretrained(
        model_path,
        subfolder="transformer",
        local_files_only=True,
        torch_dtype=torch.float32 if mode == "full" else frozen_dtype,
    )
    # Load CPU text encoders in FP32 for compatibility; move them explicitly below.
    pipe = load_sd3_pipeline(
        model_path,
        transformer=transformer,
        torch_dtype=torch.float32 if args.text_encoder_device == "cpu" else frozen_dtype,
    )
    parameters = configure_trainable(
        pipe,
        mode,
        rank=getattr(args, "rank", 64),
        lora_dropout=getattr(args, "lora_dropout", 0.0),
    )
    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    pipe.vae.to(accelerator.device, dtype=torch.float32)
    text_device = torch.device("cpu") if args.text_encoder_device == "cpu" else accelerator.device
    text_dtype = torch.float32 if text_device.type == "cpu" else frozen_dtype
    for encoder in (pipe.text_encoder, pipe.text_encoder_2, pipe.text_encoder_3):
        encoder.to(text_device, dtype=text_dtype)
    # Preserve the training schedule; inference changes scheduler.timesteps in place.
    noise_scheduler = copy.deepcopy(pipe.scheduler)
    optimizer = torch.optim.AdamW(
        parameters, lr=args.learning_rate, weight_decay=args.adam_weight_decay
    )
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps,
        num_training_steps=args.max_train_steps,
    )
    transformer, optimizer, loader = accelerator.prepare(transformer, optimizer, loader)
    progress = TrainingProgress()
    # The LR scheduler advances exactly once per successful optimizer step.
    accelerator.register_for_checkpointing(lr_scheduler, progress)
    if checkpoint:
        accelerator.load_state(str(checkpoint))
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "run_config.json").write_text(
            json.dumps(run_config, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    accelerator.init_trackers(f"sd3-{mode}", config={k: str(v) for k, v in run_config.items()})
    accelerator.print(
        f"Mode: {mode}; trainable Transformer parameters: {sum(p.numel() for p in parameters):,}"
    )
    accelerator.print("VAE and all three text encoders are frozen; text encoding uses no_grad.")
    steps = tqdm(
        total=args.max_train_steps,
        initial=progress.global_step,
        disable=not accelerator.is_local_main_process,
        desc=f"SD3 {mode}",
    )
    optimizer.zero_grad(set_to_none=True)
    while progress.global_step < args.max_train_steps:
        current_epoch = progress.epoch
        loader.set_epoch(progress.epoch)
        start_batch = progress.next_batch
        epoch_loader = (
            accelerator.skip_first_batches(loader, start_batch) if start_batch else loader
        )
        transformer.train()
        for batch_index, batch in enumerate(epoch_loader, start=start_batch):
            with accelerator.accumulate(transformer):
                with torch.no_grad():
                    pixels = batch["pixel_values"].to(accelerator.device, dtype=torch.float32)
                    latents = pipe.vae.encode(pixels).latent_dist.sample()
                    latents = (
                        latents - pipe.vae.config.shift_factor
                    ) * pipe.vae.config.scaling_factor
                    latents = latents.to(dtype=frozen_dtype)
                    captions = [
                        "" if random.random() < args.caption_dropout else caption
                        for caption in batch["caption"]
                    ]
                    embeddings, _, pooled, _ = pipe.encode_prompt(
                        prompt=captions,
                        prompt_2=captions,
                        prompt_3=captions,
                        device=text_device,
                        do_classifier_free_guidance=False,
                        max_sequence_length=args.max_sequence_length,
                    )
                    embeddings = embeddings.to(accelerator.device, dtype=frozen_dtype)
                    pooled = pooled.to(accelerator.device, dtype=frozen_dtype)
                with accelerator.autocast():
                    loss = flow_matching_loss(
                        transformer,
                        latents,
                        embeddings,
                        pooled,
                        noise_scheduler,
                        args,
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite training loss at step {progress.global_step}"
                    )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(parameters, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                lr_scheduler.step()
                progress.global_step += 1
                progress.next_batch = batch_index + 1
                if progress.next_batch == len(loader):
                    progress.epoch += 1
                    progress.next_batch = 0
                logged_loss = accelerator.reduce(loss.detach(), reduction="mean").item()
                accelerator.log(
                    {"loss": logged_loss, "lr": lr_scheduler.get_last_lr()[0]},
                    step=progress.global_step,
                )
                steps.update(1)
                steps.set_postfix(loss=f"{logged_loss:.5f}")
                if progress.global_step % args.checkpointing_steps == 0:
                    checkpoint_dir = output_dir / f"checkpoint-{progress.global_step}"
                    accelerator.save_state(str(checkpoint_dir))
                    accelerator.wait_for_everyone()
                    if accelerator.is_main_process:
                        (checkpoint_dir / "run_config.json").write_text(
                            json.dumps(run_config, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                    accelerator.wait_for_everyone()
                if progress.global_step >= args.max_train_steps:
                    break
        else:
            # The final AMP step can be skipped; still advance to the next epoch.
            if progress.epoch == current_epoch:
                progress.epoch += 1
                progress.next_batch = 0
    steps.close()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_export(pipe, accelerator.unwrap_model(transformer), output_dir, mode)
        accelerator.print(
            f"Saved inference weights to {output_dir / ('pipeline' if mode == 'full' else 'lora')}"
        )
    accelerator.wait_for_everyone()
    accelerator.end_training()
