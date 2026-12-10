import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def load_weights(model_cls, path: Path, device):
    with safe_open(path, framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
    if metadata.get("model") != model_cls.__name__:
        raise ValueError(f"Expected {model_cls.__name__} weights, got {metadata.get('model')!r}.")
    model = model_cls(**json.loads(metadata["config"]))
    model.load_state_dict(load_file(path, device="cpu"), strict=True)
    return model.eval().to(device)


def export_training_checkpoint(model_cls, checkpoint: Path, path: Path) -> None:
    trained = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = model_cls(**trained["hyper_parameters"])
    model.load_state_dict(trained["state_dict"], strict=True)
    state = {name: tensor.detach().contiguous() for name, tensor in model.state_dict().items()}
    save_file(state, path, metadata={"model": model_cls.__name__, "config": json.dumps(dict(model.hparams))})


def main() -> None:
    from svg_mapper.models.clip_latent_flow import ClipLatentFlow
    from svg_mapper.models.knot_flow import KnotFlow

    parser = argparse.ArgumentParser(description="Export trained decoder and prior weights for inference.")
    parser.add_argument("--decoder", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    export_training_checkpoint(KnotFlow, args.decoder, args.output / "decoder.safetensors")
    export_training_checkpoint(ClipLatentFlow, args.prior, args.output / "prior.safetensors")
