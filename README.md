# KnotFlow

**Geometry-Native Flow Matching over B&eacute;zier Knots for Structured Vector Graphics Generation**  
Jin Zhou, Pengfei Xu, and Hui Huang · AAAI 2027

[Project page](https://doudin404.github.io/KnotFlow/) · [Paper](https://doudin404.github.io/KnotFlow/assets/KnotFlow.pdf)

KnotFlow generates SVGs directly as 13-channel B&eacute;zier knot sequences. This tree includes the knot Transformer, the text-to-image CLIP prior, SVG export, and the data preparation and training entry points for ColorSVG-100K and FIGR-SVG.

## Inference

Pretrained KnotFlow weights are not included in this repository. See the [model card](MODEL_CARD.md) for the two model tracks. The inference command below assumes a matching checkpoint pair; you can also train and export your own pair using the instructions below.

Install a PyTorch build for your hardware, then install the package with its OpenCLIP dependency:

```bash
python -m pip install -e '.[text]'
knotflow --weights weights/colorsvg --clip-weights /path/to/open_clip_model.safetensors \
  --prompt 'a colorful ambulance icon' --output outputs/ambulance.svg
```

Each track uses its own matching `decoder.safetensors` and `prior.safetensors`. The weights include their model configurations, so inference does not need a processed dataset. Use the original [OpenCLIP ViT-H/14 weights](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K/blob/1c2b8495b28150b8a4922ee1c8edee224c284c0c/open_clip_model.safetensors) with SHA-256 `0084e75319a50ad85ef45377bad5bc38f2f58824459eb690048d51c9f8863be5`. The command verifies the file against the CLIP basis recorded in the prior. `--device cpu` is supported for small runs; a CUDA device is recommended.

Defaults are one candidate, 30 prior steps and 60 SVG steps with Euler integration; no reranking. The figure and benchmark archives used separate sampling settings. In particular, the archived 2,000-case launchers used 160 SVG steps and variance scales of 0.10 for ColorSVG and 0.20 for FIGR-SVG.

## Training

```bash
python -m pip install -e '.[text,prep,train]'
```

Download [ColorSVG-100K](https://github.com/amcghm/ColorSVG-100K#-download) or the [IconShop split of FIGR-SVG](https://github.com/kingnobro/IconShop#dataset) from its provider. The [ColorSVG-100K dataset terms](https://github.com/amcghm/ColorSVG-100K#-license) and the [FIGR-8 source-image notices](https://github.com/marcdemers/FIGR-8#license) are separate from this code release. No dataset or OpenCLIP weights are redistributed here. Prepare the training and validation splits separately. The following commands show one ColorSVG split; repeat them for validation using `colorsvg_val` and its source JSON.

```bash
python tools/segment_tensor/process.py --dataset colorsvg_train --json-path train.json \
  --output-dir processed
python tools/clip_features/extract_svg_clip_features.py --segment-root processed/colorsvg_train \
  --output-dir clip_image/colorsvg_train --pretrained "$CLIP_WEIGHTS"
python tools/clip_features/extract_segment_text_clip_features.py --segment-root processed/colorsvg_train \
  --output-dir clip_text/colorsvg_train --model ViT-H-14 --pretrained "$CLIP_WEIGHTS"
```

Set `CLIP_WEIGHTS` to the OpenCLIP file above before feature extraction. Preprocessing uses 256 relative B&eacute;zier knots, nonzero fill, and simplification tolerance 0.008. Use `iconshop_train` and `iconshop_val` for FIGR-SVG. Text feature extraction uses raw ColorSVG labels and all FIGR-SVG labels.

```bash
knotflow-train --train-knots processed/colorsvg_train --val-knots processed/colorsvg_val \
  --train-image-clip clip_image/colorsvg_train --val-image-clip clip_image/colorsvg_val \
  --config configs/colorsvg.json --output outputs/decoder \
  --batch-size 64 --grad-accumulation 4 --precision 16-mixed
python scripts/train_clip_latent_flow.py \
  --train-segment-root processed/colorsvg_train --val-segment-root processed/colorsvg_val \
  --train-image-clip-root clip_image/colorsvg_train --val-image-clip-root clip_image/colorsvg_val \
  --train-text-clip-root clip_text/colorsvg_train --val-text-clip-root clip_text/colorsvg_val \
  --output-dir outputs/prior --sigma-txt 0.025 --sigma-perturb-std 0.25 --warmup-steps 1500
```

Use `configs/figr.json` for the FIGR-SVG generator. The training commands provide a clean run from scratch; they do not replay the internal checkpoint continuations that produced the paper checkpoints.

Export both trained checkpoints before running `knotflow` with the new model:

```bash
knotflow-export --decoder /path/to/decoder.ckpt --prior /path/to/prior.ckpt \
  --output weights/my-model
```

## License

The source code is available under the [MIT License](LICENSE). This license does not cover pretrained model weights or third-party datasets.
