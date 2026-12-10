from __future__ import annotations

import argparse
import sys
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from svg_mapper.data.clip_latent_dataset import ClipLatentPairDataset
from svg_mapper.models.clip_latent_flow import ClipLatentFlow


def parse_devices(value: str):
    if value == "auto":
        return "auto"
    if "," in value:
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    return int(value)


def parse_limit(value: str | None):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if any(char in text for char in ".eE"):
        return float(text)
    return int(text)


def load_initial_weights(model: ClipLatentFlow, checkpoint_path: str | Path) -> None:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = payload.get("state_dict", payload)
    if not isinstance(state_dict, dict):
        raise TypeError(
            f"Checkpoint {checkpoint_path} does not contain a state dictionary."
        )
    model.load_state_dict(state_dict, strict=True)


def build_checkpoint_callbacks(
    output_dir: Path,
    run_name: str,
    *,
    save_top_k: int,
) -> list[ModelCheckpoint]:
    best_checkpoint = ModelCheckpoint(
        dirpath=str(output_dir / "checkpoints"),
        filename=f"{run_name}-{{epoch:04d}}-{{step:08d}}",
        monitor="val/loss",
        mode="min",
        save_top_k=save_top_k,
        save_last=False,
        enable_version_counter=False,
    )
    latest_checkpoint = ModelCheckpoint(
        dirpath=str(output_dir / "checkpoints"),
        filename="last",
        monitor=None,
        save_top_k=1,
        save_last=False,
        enable_version_counter=False,
    )
    return [best_checkpoint, latest_checkpoint]


def build_dataset(args: argparse.Namespace, split: str) -> ClipLatentPairDataset:
    text_roots = [getattr(args, f"{split}_text_clip_root")]
    if split == "train":
        text_roots.extend(args.train_text_clip_extra_root)
    return ClipLatentPairDataset(
        getattr(args, f"{split}_segment_root"),
        getattr(args, f"{split}_image_clip_root"),
        text_roots,
        cache_segment_shards=not args.no_cache_segment_shards,
        cache_clip_shards=not args.no_cache_clip_shards,
        max_clip_cache_shards=args.max_clip_cache_shards,
        random_text_feature_view=split == "train" and len(text_roots) > 1,
        require_clip_basis_identity=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train text-to-image CLIP latent flow.")
    parser.add_argument("--train-segment-root", required=True)
    parser.add_argument("--val-segment-root", required=True)
    parser.add_argument("--train-image-clip-root", required=True)
    parser.add_argument("--val-image-clip-root", required=True)
    parser.add_argument("--train-text-clip-root", required=True)
    parser.add_argument(
        "--train-text-clip-extra-root",
        action="append",
        default=[],
        help="Additional aligned text-feature view; one is sampled per train item.",
    )
    parser.add_argument("--val-text-clip-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", default="clip_latent_flow")
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument("--resume-from-checkpoint")
    checkpoint_group.add_argument(
        "--init-from-checkpoint",
        help="Load model weights only and rebuild optimizer/scheduler state.",
    )
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-shuffle", action="store_true")
    parser.add_argument("--no-cache-segment-shards", action="store_true")
    parser.add_argument("--no-cache-clip-shards", action="store_true")
    parser.add_argument(
        "--max-clip-cache-shards",
        type=int,
        help="Maximum cached shards per image/text feature store.",
    )
    parser.add_argument("--dim", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--depth", type=int, default=10)
    parser.add_argument("--sigma-txt", type=float, default=0.02)
    parser.add_argument("--sigma-img", type=float, default=0.001)
    parser.add_argument("--sigma-perturb-std", type=float, default=0.0)
    parser.add_argument("--flow-l2", type=float, default=1e-6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--max-epochs", type=int, default=-1)
    parser.add_argument("--accelerator", default="auto")
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--strategy", default="auto")
    parser.add_argument("--precision", default="32-true")
    parser.add_argument("--limit-train-batches")
    parser.add_argument("--limit-val-batches")
    parser.add_argument("--val-check-interval", type=float)
    parser.add_argument("--check-val-every-n-epoch", type=int, default=1)
    parser.add_argument("--log-every-n-steps", type=int, default=50)
    parser.add_argument("--save-top-k", type=int, default=1)
    args = parser.parse_args()

    train_dataset = build_dataset(args, "train")
    val_dataset = build_dataset(args, "val")
    for name in (
        "clip_basis_sha256",
        "clip_model_family",
        "clip_open_clip_version",
    ):
        train_value = getattr(train_dataset, name)
        val_value = getattr(val_dataset, name)
        if train_value != val_value:
            raise ValueError(
                f"Train/val {name} differ: train={train_value!r}, val={val_value!r}."
            )
    if train_dataset.image_feature_dim != args.dim:
        raise ValueError(
            f"--dim={args.dim} does not match train image feature dim "
            f"{train_dataset.image_feature_dim}."
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=not args.no_shuffle,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    model = ClipLatentFlow(
        dim=args.dim,
        width=args.width,
        depth=args.depth,
        sigma_txt=args.sigma_txt,
        sigma_img=args.sigma_img,
        sigma_perturb_std=args.sigma_perturb_std,
        flow_l2=args.flow_l2,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        clip_basis_sha256=train_dataset.clip_basis_sha256,
        clip_model_family=train_dataset.clip_model_family,
        clip_open_clip_version=train_dataset.clip_open_clip_version,
    )
    if args.init_from_checkpoint:
        load_initial_weights(model, args.init_from_checkpoint)

    output_dir = Path(args.output_dir)
    logger = TensorBoardLogger(save_dir=str(output_dir), name="tensorboard", version="")
    checkpoint_callbacks = build_checkpoint_callbacks(
        output_dir,
        args.run_name,
        save_top_k=args.save_top_k,
    )
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=parse_devices(str(args.devices)),
        strategy=args.strategy,
        precision=args.precision,
        max_epochs=args.max_epochs,
        logger=logger,
        callbacks=checkpoint_callbacks,
        check_val_every_n_epoch=args.check_val_every_n_epoch,
        val_check_interval=args.val_check_interval,
        log_every_n_steps=args.log_every_n_steps,
        limit_train_batches=parse_limit(args.limit_train_batches),
        limit_val_batches=parse_limit(args.limit_val_batches),
    )
    trainer.fit(model, train_loader, val_loader, ckpt_path=args.resume_from_checkpoint)


if __name__ == "__main__":
    main()
