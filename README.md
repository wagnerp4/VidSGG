# M3SGG2

Clean, modern successor to [`wagnerp4/m3sgg`](https://github.com/wagnerp4/m3sgg) for **Video Scene Graph Generation (VidSGG)** research, benchmarking, and training on **Action Genome** (with clean extension paths to PVSG and Ego4D-EASG).

> **Provenance & Boundary:** [`wagnerp4/m3sgg`](https://github.com/wagnerp4/m3sgg) (v1, frozen at commit `04542d4`) was built manually from scratch. `m3sgg2` marks a clean architectural break and the start of agent-assisted research engineering — dropping legacy Python 3.6 Faster R-CNN C++ debt and parallel config sprawl in favor of a modern PyTorch 2.2+ / `timm` DINOv2 codebase.

## Architecture

`m3sgg2` cleanly separates **two first-class model families** behind a **single canonical Action Genome evaluator** (both `With Constraint` and `No Constraint`, `R@10/20/50/100` & `mR@10/20/50/100`) and a single dataclass+YAML config system:

1. **One-Stage End-to-End Family** (`src/m3sgg2/models/one_stage/`) — raw video frames + COCO-style Action Genome annotations:
   - **RTAformer** (ACCV 2026, `DINOv2 ViT-S/B/L-14`, current Action Genome SGDet SOTA: `52.9 / 38.3` WC R@20/mR@20)
   - **UNO** (WACV 2026, `DINOv2` object-centric slots)
   - **OED** (CVPR 2024, `ResNet-50` DETR + PRM)
2. **Two-Stage Proposal Family** (`src/m3sgg2/models/two_stage/`) — cached detector proposals/features:
   - **STTran**, **DSG-DETR**, **TEMPURA**, **STKET**
   - **ImparTail** (CVPR 2025 Highlight) drop-in curriculum loss-masking debiaser (`src/m3sgg2/models/two_stage/impartail_loss.py`)

## Quick Start

```bash
# 1. Create Python 3.10 environment with uv
uv venv --python 3.10
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
uv pip install -e ".[dev]"

# 2. Run unit tests (canonical evaluator, ImparTail loss, config/registry)
pytest

# 3. Fetch upstream SOTA reference repositories into third_party/
bash scripts/setup/fetch_baselines.sh

# 4. Verify Action Genome dataset layout (master archive on F:\DATA\VIDEO\action_genome)
python scripts/data/prepare_action_genome.py --data-root /mnt/f/DATA/VIDEO/action_genome --check
```

## Reproduction & Research Roadmap

1. **Verify zero-training evaluation** by reproducing `RTAformer` released checkpoints (`temporal_ViT-S/B/L.pth`) on full Action Genome test (`45.1/30.9`, `50.1/35.6`, `52.9/38.3` WC SGDet).
2. **Integrate `OED`, `UNO`, and `ImparTail`** under the shared evaluator for apples-to-apples comparisons.
3. **Reproduce `RTAformer` training** (`ViT-B/14` spatial 32 ep + temporal 15 ep) on remote GPUs (vast.ai).
4. **Push past SOTA:** combine transition-aware DINOv2 decoding with long-tail debiasing (`ImparTail` / logit adjustment), stronger spatial detectors (`RF-DETR` / `D-FINE`), and geometric/VLM priors.
