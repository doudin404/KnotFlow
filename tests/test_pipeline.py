from pathlib import Path
from xml.etree import ElementTree

import lightning.pytorch as pl
import numpy as np
import torch
from torch.utils.data import DataLoader

from svg_mapper.export_svg import knots_to_svg
from svg_mapper.models.clip_latent_flow import ClipLatentFlow
from svg_mapper.models.knot_flow import KnotFlow


def test_prefix_closed_paths_and_element_fill():
    rows = np.zeros((5, 13), dtype=np.float32)
    rows[:2, :2] = [[-0.5, 0], [0.5, 0]]
    rows[:2, 6] = 1
    rows[1, 7:9] = 1
    rows[3:, 6:9] = 1
    rows[0, 9:13] = [1, 0, 0, 1]
    rows[1, 9:13] = [0, 0, 1, 1]
    path, = ElementTree.fromstring(knots_to_svg(rows))
    assert path.get("fill") == "#800080"
    assert path.get("fill-rule") == "nonzero"
    curve = path.get("d")
    assert curve.startswith("M 64.0000 128.0000")
    assert curve.endswith("64.0000 128.0000 Z")
    assert curve.count("M ") == 1


def trainer(tmp_path: Path):
    return pl.Trainer(
        accelerator="cpu", devices=1, fast_dev_run=True, logger=False,
        enable_progress_bar=False, default_root_dir=tmp_path,
    )


def test_decoder_trains_and_samples(tmp_path):
    torch.manual_seed(1)
    model = KnotFlow(max_segments=8, d_model=32, num_heads=4, num_layers=2, condition_dim=16)
    rows = torch.randn(2, 8, 13).clamp(-1, 1)
    rows[:, :, 6:9] = 0
    rows[:, :3, 6] = 1
    rows[:, 2, 7:9] = 1
    rows[:, :, 9:] = rows[:, :, 9:].clamp(0, 1)
    features = torch.randn(2, 16)
    loader = DataLoader([{"segments": r, "clip_feature": f} for r, f in zip(rows, features)], batch_size=2)
    before = model.output_proj.weight.detach().clone()
    trainer(tmp_path).fit(model, loader, loader)
    assert not torch.equal(before, model.output_proj.weight)
    result = model.eval().sample(features, steps=3)
    assert result.shape == (2, 8, 13) and torch.isfinite(result).all()
    assert torch.isin(result[..., 6:9], torch.tensor([0., 1.])).all()


def test_clip_prior_trains_and_samples(tmp_path):
    torch.manual_seed(2)
    model = ClipLatentFlow(dim=16, width=32, depth=1)
    text, image = torch.randn(2, 16), torch.randn(2, 16)
    loader = DataLoader([{"text_clip_feature": t, "image_clip_feature": i} for t, i in zip(text, image)], batch_size=2)
    before = next(model.parameters()).detach().clone()
    trainer(tmp_path).fit(model, loader, loader)
    assert not torch.equal(before, next(model.parameters()))
    out = model.eval().shift(text, steps=3)
    torch.testing.assert_close(out.norm(dim=-1), torch.ones(2))


def test_training_checkpoint_export(tmp_path):
    from svg_mapper.weights import export_training_checkpoint, load_weights

    model = KnotFlow(max_segments=8, d_model=32, num_heads=4, num_layers=1, condition_dim=16)
    checkpoint, weights = tmp_path / "train.ckpt", tmp_path / "decoder.safetensors"
    torch.save({"state_dict": model.state_dict(), "hyper_parameters": dict(model.hparams)}, checkpoint)
    export_training_checkpoint(KnotFlow, checkpoint, weights)
    restored = load_weights(KnotFlow, weights, "cpu")
    assert restored.hparams.max_segments == 8
    torch.testing.assert_close(restored.state_dict(), model.state_dict())
