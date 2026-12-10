import argparse
import json
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from svg_mapper.data.segment_tensor_dataset import SegmentTensorShardDataset
from svg_mapper.models.knot_flow import KnotFlow


def load_dataset(path: Path, clip: Path, capacity: int):
    data = SegmentTensorShardDataset(path, clip_feature_root=clip)
    contract = (data.geometry_format, data.geometry_encoding, data.structure_encoding, data.svg_fill_rule)
    if contract != ("knots", "control_points", "flags", "nonzero"):
        raise ValueError(f"{path}: expected relative knots, flags and nonzero fill; got {contract}.")
    if not len(data) or data[0]["segments"].shape != (capacity, 13):
        raise ValueError(f"{path}: expected nonempty data with {capacity} rows and 13 channels.")
    return data


def main():
    parser = argparse.ArgumentParser(description="Train the image-conditioned KnotFlow generator.")
    for option in ("train-knots", "val-knots", "train-image-clip", "val-image-clip", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--config", type=Path, help="JSON keyword arguments for KnotFlow.")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--grad-accumulation", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--limit-train-batches", type=int)
    parser.add_argument("--limit-val-batches", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--devices", default="auto")
    parser.add_argument("--precision", default="32-true")
    args = parser.parse_args()
    pl.seed_everything(args.seed, workers=True)
    config = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    model = KnotFlow(**config)
    capacity = model.hparams.max_segments
    train = load_dataset(args.train_knots, args.train_image_clip, capacity)
    val = load_dataset(args.val_knots, args.val_image_clip, capacity)
    options = dict(batch_size=args.batch_size, num_workers=args.workers,
                   pin_memory=torch.cuda.is_available(), persistent_workers=args.workers > 0)
    devices = int(args.devices) if args.devices.isdigit() else args.devices
    trainer = pl.Trainer(
        default_root_dir=args.output, accelerator="auto", devices=devices, precision=args.precision,
        max_epochs=args.epochs, accumulate_grad_batches=args.grad_accumulation,
        limit_train_batches=1.0 if args.limit_train_batches is None else args.limit_train_batches,
        limit_val_batches=1.0 if args.limit_val_batches is None else args.limit_val_batches,
        callbacks=[ModelCheckpoint(monitor="val/loss", mode="min", save_last=True)],
    )
    trainer.fit(model, DataLoader(train, shuffle=True, **options), DataLoader(val, **options),
                ckpt_path=str(args.resume) if args.resume else None)


if __name__ == "__main__":
    main()
