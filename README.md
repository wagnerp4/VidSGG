<p align="center">
  <img src="assets/banner.png" alt="M3SGG: a fox drawn as a scene graph next to the model families one-stage, two-stage, temporal and debiasing" width="800"/>
</p>

<div align="center">

# M3SGG

[![Documentation](https://img.shields.io/github/actions/workflow/status/wagnerp4/m3sgg/docs.yml?label=docs&color=337ab7)](https://wagnerp4.github.io/m3sgg/)
[![Python](https://img.shields.io/badge/python-3.10%2B-337ab7?logo=python&logoColor=ffffff)](https://www.python.org/downloads/)
[![GitHub Stars](https://img.shields.io/github/stars/wagnerp4/m3sgg?color=337ab7)](https://github.com/wagnerp4/m3sgg/stargazers)
[![GitHub Forks](https://img.shields.io/github/forks/wagnerp4/m3sgg?color=337ab7)](https://github.com/wagnerp4/m3sgg/network/members)
[![GitHub Contributors](https://img.shields.io/github/contributors/wagnerp4/m3sgg?color=337ab7)](https://github.com/wagnerp4/m3sgg/graphs/contributors)

**Distilling a zoo of video scene graph models into the best lightweight one that runs anywhere**

The aim is to benchmark every video scene graph generation (VidSGG) family on the same Action Genome data, metric and devices, and use the best as teachers for one small student model. So far one checkpoint is measured.

</div>

## Goals

**Main quest: distil the zoo.** Benchmark every VidSGG family on the same data, metric and hardware, then use the best of them as teachers for one small student that runs on a CPU, a consumer GPU or a laptop.

**Side quest: our own models.** Alongside distillation, design new lightweight scene-graph heads that build on what the zoo shows works, and test them under the same protocol. Open directions:
- temporal models that reuse spatial features across frames (the RTAformer cache and temporal fine-tune scripts are the first step);
- long-tail debiasing of the predicate heads (ImparTail-style loss masking, post-hoc prior correction);
- architectures chosen by measured latency on the target device, not by parameter count alone.

## Results

### RTAformer on Action Genome (SGDet)

Action Genome test, SGDet, IoU 0.5. "Paper" is RTAformer Table 1 [1] on the full test set. "Ours" is the RTAformer evaluator ported into this repo (`scripts/eval/run_rtaformer_eval.py`) on **the first 200 test videos** of `ag_test_coco_style.json` (6,351 frames), using the released checkpoint `temporal_ViT-S.pth`, on a GTX 1060 6 GB. It is a subset, not the full 1,750-video test set, so numbers can differ from the paper by a few points.

| Model | Protocol | WC R@20 | WC mR@20 | NC R@20 | NC mR@20 |
| --- | --- | ---: | ---: | ---: | ---: |
| RTAformer ViT-S/14 | Paper | 45.1 | 30.9 | 49.7 | 45.0 |
| RTAformer ViT-S/14 | Ours, 200 videos | 45.45 | 30.03 | 50.22 | 45.87 |

Full metrics for our ViT-S run (200 videos):

| Constraint | R@10 | R@20 | R@50 | R@100 | mR@10 | mR@20 | mR@50 | mR@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| With Constraint | 38.41 | 45.45 | 51.07 | 54.99 | 23.68 | 30.03 | 33.92 | 36.85 |
| No Constraint | 40.43 | 50.22 | 57.89 | 62.26 | 28.37 | 45.87 | 56.76 | 61.32 |

Inference speed on GTX 1060 6 GB: **0.8 frames/s** for ViT-S (temporal stage, 4 reference frames, bf16 autocast emulated on Pascal). This includes frame loading from disk.

Not measured yet (paper values shown for reference):

| Model | Paper WC R@20 / mR@20 | Paper NC R@20 / mR@20 | Status |
| --- | ---: | ---: | --- |
| RTAformer ViT-B/14 | 50.1 / 35.6 | 55.0 / 50.7 | checkpoint present, eval not run |
| RTAformer ViT-L/14 | 52.9 / 38.3 | 57.8 / 53.5 | [released](https://github.com/sejong-rcv/RTAformer/releases/tag/v1.0.0), not downloaded, eval not run |

`spatial_base.pth` is the initialisation for spatial-stage training, not a finished model, so it is not evaluated.

### Model zoo

| Model | Type | Status in this repo | Used via |
| --- | --- | --- | --- |
| RTAformer (ACCV 2026) | One-stage, DINOv2 ViT-S/B/L-14, temporal | ViT-S measured (subset); ViT-B checkpoint present; demo rendered with ViT-B | `m3sgg2.models.one_stage.rtaformer`, `scripts/eval/run_rtaformer_eval.py` |
| UNO (WACV 2026) | One-stage, DINOv2 object-centric slots | implemented, no evaluation yet | `m3sgg2.models.one_stage.uno` |
| OED (CVPR 2024) | One-stage, ResNet-50 DETR + PRM | implemented, no evaluation yet | `m3sgg2.models.one_stage.oed` |
| STTran, DSG-DETR, TEMPURA, STKET | Two-stage, cached detector proposals | v1 code only, not ported to v2, no evaluation under this protocol | `m3sgg.core.models` (v1) |
| ImparTail (CVPR 2025) | Curriculum loss-masking debiaser | implemented as a loss, no evaluation yet | `m3sgg2.models.two_stage.impartail_loss` |

## Demo: RTAformer ViT-B on an Action Genome test clip

Clip `frames/VW4UD.mp4` (73 annotated frames). It was picked by a rule fixed before looking at any model output: at least 50 annotated frames, at most 6 object classes, then the most predicate types in the ground truth (`scripts/demo/select_demo_clip.py`). It was not picked for how well the model does on it, so it is not representative of the benchmark numbers above.

Each frame shows the top-4 predicted triplets (person → predicate → object). The white box is the person; the coloured boxes are the objects in the listed triplets.

![RTAformer ViT-B predictions on an Action Genome test clip](assets/demo_rtaformer_vitb.gif)

Predictions for every frame are in [`results/demo/VW4UD_predictions.json`](results/demo/VW4UD_predictions.json). To regenerate:

```bash
python scripts/demo/render_rtaformer_demo.py \
  --ag-path /path/to/action_genome \
  --checkpoint /path/to/checkpoints/rtaformer/temporal_ViT-B.pth \
  --backbone vit_base_patch14_dinov2 --video frames/VW4UD.mp4 \
  --out-gif assets/demo_rtaformer_vitb.gif --out-json results/demo/VW4UD_predictions.json
```

## Installation

- Python 3.10 (tested with 3.10.19).
- PyTorch with CUDA. Pascal GPUs (GTX 10xx, compute capability 6.1) need torch 2.5.1 with cu124. Newer CUDA builds exclude sm_61, and `m3sgg2.utils.device.resolve_device` then falls back to the CPU with a warning.

```bash
uv venv --python 3.10 && source .venv/bin/activate
# Pascal (e.g. GTX 1060)
uv pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
# Ampere or newer: uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install -e ".[dev]"
python -m pytest -o addopts="" tests/test_*.py   # v2 tests
```

Optional: `bash scripts/setup/fetch_baselines.sh` clones the upstream reference repositories into `third_party/` (gitignored).

## Data and checkpoints

- **Action Genome**: annotations in COCO style (`ag_test_coco_style.json`, `ag_train_coco_style.json`) and extracted frames. Frames are extracted from the Charades videos with `scripts/data/dump_ag_frames.py`; verify the layout with `scripts/data/prepare_action_genome.py --check`.
- **Checkpoints** are not redistributed here. Download them from the [RTAformer release](https://github.com/sejong-rcv/RTAformer/releases/tag/v1.0.0) and point `CKPT_DIR` (subset script) or `--checkpoint` at them.
- `scripts/eval/run_test_subset.sh` evaluates the ViT-S and ViT-B checkpoints on the first `N` test videos (default 200). To run only ViT-S, delete the ViT-B `run_one` line first.

## History

The v1 code (Faster R-CNN based, Streamlit app, Sphinx docs) is still in this repo (`src/m3sgg/`, `fasterRCNN/`, `docs/`); its last v1-only state is commit `04542d4`. The documentation site describes v1. The v2 code in `src/m3sgg2/` is the current codebase. It was merged into this repo from the former `m3sgg2` repository (history preserved).

## Roadmap

1. Evaluate RTAformer ViT-B and ViT-L on the same 200-video subset, then on the full test set.
2. Run OED, UNO, and the two-stage models under the same evaluator, with and without ImparTail.
3. Distil the best teacher into a small student and measure latency on CPU, Apple GPU and the browser.

## References

1. RTAformer. ACCV 2026. [arXiv:2610.20091](https://arxiv.org/abs/2610.20091), [code](https://github.com/sejong-rcv/RTAformer)
2. Y. Cong et al. *Spatial-Temporal Transformer for Dynamic Scene Graph Generation (STTran).* ICCV 2021. https://github.com/yrcong/STTran
3. J. Ji et al. *Action Genome: Actions as Compositions of Spatio-Temporal Scene Graphs.* CVPR 2020.
4. Action Genome toolkit: https://github.com/JingweiJ/ActionGenome
