# KnotFlow weights

Each track has an independently trained text-to-CLIP prior and a knot-flow decoder. Keep the prior and decoder from the same track together. Both use the same official OpenCLIP ViT-H/14 weights; those third-party weights are not included.

| Track | Output domain | Decoder | Text prior |
| --- | --- | --- | --- |
| ColorSVG-100K | Color icons and illustrations | 335 MiB | 426 MiB |
| FIGR-SVG | Monochrome icons | 335 MiB | 426 MiB |

The four safetensors files contain model parameters and constructor configuration only. They omit optimizer state, training loops, and dataset paths. ColorSVG uses the matching per-channel source prior statistics recorded in the decoder; FIGR-SVG uses a unit Gaussian. The supplied CLI does not need training samples or precomputed feature shards.

## Training data

- ColorSVG-100K: [SVGBuilder's dataset release](https://github.com/amcghm/ColorSVG-100K#-license) identifies CC BY-NC-SA 4.0 and describes the dataset as intended for academic research.
- FIGR-SVG: we use the [IconShop split](https://github.com/kingnobro/IconShop#dataset) of [FIGR-8-SVG](https://github.com/marcdemers/FIGR-8-SVG). The [original FIGR-8 release](https://github.com/marcdemers/FIGR-8#license) distinguishes the dataset's MIT notice from the individual images' terms.

The archives do not include training images, labels, processed tensors, or third-party OpenCLIP weights. The dataset terms above describe the sources; they do not declare the license for these model files.

The default sampler uses Euler integration with 30 prior steps and 60 decoder steps. Figures and evaluations in the paper use their own experimental settings. Prompts work best as short icon categories or descriptions.

The current representation generates closed, solid-filled paths with compound contours and element fills. It does not synthesize native SVG strokes, gradients, patterns, or richer compositing operations.
