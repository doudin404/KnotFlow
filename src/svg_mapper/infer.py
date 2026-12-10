import argparse
import hashlib
from pathlib import Path

import torch
from torch.nn.functional import normalize

from svg_mapper.export_svg import knots_to_svg
from svg_mapper.models.clip_latent_flow import ClipLatentFlow
from svg_mapper.models.knot_flow import KnotFlow
from svg_mapper.weights import load_weights


def verify_clip_basis(prior: ClipLatentFlow, weights: Path) -> None:
    expected = prior.hparams.clip_basis_sha256
    if not expected:
        raise ValueError("The text prior does not record its CLIP weight identity.")
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError("The OpenCLIP file does not match the trained text prior.")


@torch.inference_mode()
def encode_prompt(prompt: str, prior: ClipLatentFlow, clip_weights: Path, device) -> torch.Tensor:
    import open_clip

    verify_clip_basis(prior, clip_weights)
    model_name = prior.hparams.clip_model_family.split(":")[1]
    encoder = open_clip.create_model(model_name, pretrained=str(clip_weights), device=device).eval()
    tokens = open_clip.get_tokenizer(model_name)([prompt]).to(device)
    with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
        embedding = encoder.encode_text(tokens)
    return normalize(embedding.float(), dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an editable SVG from a text prompt.")
    parser.add_argument("--weights", type=Path, required=True, help="Folder containing prior and decoder weights.")
    parser.add_argument("--clip-weights", type=Path, required=True, help="Matching OpenCLIP ViT-H/14 safetensors file.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--latent-steps", type=int, default=30)
    parser.add_argument("--svg-steps", type=int, default=60)
    parser.add_argument("--variance-scale", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.prompt.strip() or min(args.latent_steps, args.svg_steps) < 1 or args.variance_scale < 0:
        parser.error("Provide a nonempty prompt, positive step counts and nonnegative variance.")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    prior = load_weights(ClipLatentFlow, args.weights / "prior.safetensors", device)
    text = encode_prompt(args.prompt, prior, args.clip_weights, device)
    image = prior.shift(text, steps=args.latent_steps, variance_scale=args.variance_scale)
    del prior
    decoder = load_weights(KnotFlow, args.weights / "decoder.safetensors", device)
    torch.manual_seed(args.seed)
    svg = knots_to_svg(decoder.sample(image, steps=args.svg_steps)[0].cpu().numpy())
    if "<path " not in svg:
        raise RuntimeError("This sample has no valid contour. Try another seed.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
