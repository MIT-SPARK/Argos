<div align="center">
<h1>Argos: Adapt Rich Geometric Priors for Generalizable Online Scene-Change-Detection</h1>

<a href="https://www.multyxu.com/argos/" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/Project_Page-Argos-green" alt="Project Page"></a>
<a href="https://arxiv.org/abs/2610.10181" target="_blank" rel="noopener noreferrer"><img src="https://img.shields.io/badge/arXiv-2610.10181-b31b1b" alt="arXiv"></a>
<a href="https://huggingface.co/MultyXu/Argos"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-blue" alt="Weights"></a>
<a href="https://huggingface.co/datasets/MultyXu/Argos-CD"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Argos--CD_Dataset-yellow" alt="Dataset"></a>

<p>
  <a href="https://www.multyxu.com/">Ruihan Xu</a><sup>1</sup>&nbsp;&nbsp;
  <a href="https://scholar.google.com/citations?user=MvYkcMoAAAAJ">Jiae Yoon</a><sup>2</sup>&nbsp;&nbsp;
  <a href="https://kaichen-z.github.io/">Kaichen Zhou</a><sup>1</sup>&nbsp;&nbsp;
  <a href="https://uehwan.github.io/people/Ue-Hwan-Kim/">Ue-Hwan Kim</a><sup>2</sup>&nbsp;&nbsp;
  <a href="https://lucacarlone.mit.edu/">Luca Carlone</a><sup>1</sup>
</p>

<p><b><sup>1</sup>MIT</b>&nbsp;&nbsp; <b><sup>2</sup>Gwangju Institute of Science and Technology</b></p>
</div>

<p align="center"><img src="assets/teaser.jpg" alt="Argos teaser" width="100%"></p>

**Argos** is a feed-forward model for multi-view scene change detection. Given two visits to a
scene (any number of frames each), it predicts per-frame change masks together with cameras and
depth, by adapting the frozen [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) geometric
foundation model with a camera reader, inter-session attention and a multi-layer fusion head.
We also release **Argos-CD**, a benchmark with two synthetic datasets (HSSD, SceneSmith) and one
real-world dataset, together with the code that generates the synthetic ones
([Argos_CD_HSSD](https://github.com/MIT-SPARK/Argos_CD_HSSD),
[Argos_CD_SceneSmith](https://github.com/MIT-SPARK/Argos_CD_SceneSmith)).

## Contents

1. [Installation](#installation)
2. [Model weights](#model-weights)
3. [Quick start](#quick-start)
4. [Datasets](#datasets)
5. [Evaluation](#evaluation)
6. [Training](#training)
7. [Baselines](#baselines)
8. [Argos-SLAM](#argos-slam)
9. [License and acknowledgements](#license-and-acknowledgements)
10. [Citation](#citation)

## Installation

```bash
git clone https://github.com/MIT-SPARK/Argos.git   # submodules are not needed; install_baselines.sh fetches the ones it uses
cd Argos
conda create -n argos python=3.12 && conda activate argos

# 1. PyTorch first, built for your CUDA driver (we tested 2.11 with CUDA 12.8)
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128

# 2. Argos
pip install -e .              # inference: the VGGT-Omega and Argos models
pip install -e ".[demo]"      # + the interactive Gradio demo
pip install -e ".[train]"     # + training and evaluation
```

Install torch before Argos: otherwise `pip` installs the newest PyPI build, which may need a
newer NVIDIA driver than yours (`torch.cuda.is_available()` is then `False`).

> [!NOTE]
> The `vggt_omega` package in this repository is an extended copy of
> [VGGT-Ω](https://github.com/facebookresearch/vggt-omega)'s (same import name, upstream models
> unchanged). Installing it replaces an upstream `vggt-omega` install in the same environment.

## Model weights

Argos keeps the VGGT-Ω backbone frozen, so every Argos checkpoint holds only the trained
change-detection modules and is loaded on top of a VGGT-Ω base checkpoint.

**1. VGGT-Ω base weights (gated).** Request access on
[Hugging Face](https://huggingface.co/facebook/VGGT-Omega), then put the files in the repository
root:

| File | Used by |
|---|---|
| `vggt_omega_1b_256_text.pt` | most Argos models (256 px) |
| `vggt_omega_1b_512.pt` | the ChangeSim and VL-CMU-CD models (512 px) |

**2. Argos weights.** Download from [Hugging Face](https://huggingface.co/MultyXu/Argos) into `checkpoints/release/`:

```bash
hf download MultyXu/Argos --local-dir checkpoints/release
```

Each model lives in `checkpoints/release/<model>/<setting>/` with `model.pt`, the
`train_config.yaml` that produced it and its `metrics.json`. The Argos models:

| Setting | Trained on | Paper |
|---|---|---|
| `argos/foundation` | all training datasets, incl. real-world SceneDiff (**recommended for real-world use**) | Tab. 2–4 |
| `argos/finetune_real` | synthetic-only model fine-tuned on SceneDiff | Tab. 2 |
| `argos/synthetic_only` | all training datasets except SceneDiff (no real-world video) | Tab. 2 |
| `argos/argos_cd_hssd`, `argos/argos_cd_scenesmith`, `argos/vscd` | one VSCD dataset each | Tab. 3 |
| `argos/pscd`, `argos/changesim`, `argos/vlcmucd` | one SCD dataset each | Tab. 4, 8 |
| `argos/vscd_classic`, `argos/vscd_classic_strata` | original VSCD benchmark | Tab. 7, 9 |

Baseline weights trained in our pipeline are under `baselines/<method>/<setting>/`, and the
backbone-swap models of Tab. 5 under `sam_cd/`, `dinov2_cd/` and `pi3_cd/`. The VGGT-Ω rows of
Tab. 5 (with and without inter-session attention and the camera reader) are not released; their
configs in `config/ablation_architecture/` retrain them.

## Quick start

### Interactive demo

The demo takes two image sets or videos (one per visit) and shows the predicted changes on the
reconstructed point cloud.

```bash
pip install -e ".[demo]"
python cd_demo_gradio.py \
    --checkpoint vggt_omega_1b_256_text.pt \
    --cd-checkpoint checkpoints/release/argos/foundation/model.pt \
    --model-config checkpoints/release/argos/foundation/train_config.yaml \
    --image-resolution 256
```

To try it, upload the frames in `examples/tabletop/session1/` as the first visit and those in
`examples/tabletop/session2/` as the second.

### Python

```python
from glob import glob

import torch
import yaml

from vggt_omega.models.argos import Argos
from vggt_omega.models.cd_state import load_trained_state_dict
from vggt_omega.utils.load_fn import load_and_preprocess_images

release = "checkpoints/release/argos/foundation"
cfg = yaml.safe_load(open(f"{release}/train_config.yaml"))["model"]
model = Argos(
    enable_alignment=False,
    enable_inter_session_attn=cfg["enable_inter_session_attn"],
    camera_reader_type=cfg["camera_reader_type"],
).eval()
model.load_state_dict(torch.load("vggt_omega_1b_256_text.pt"), strict=False)  # frozen backbone
load_trained_state_dict(model, torch.load(f"{release}/model.pt")["model"])    # change detection
model = model.cuda()

visit_0 = sorted(glob("examples/tabletop/session1/*.png"))  # any number of frames per visit
visit_1 = sorted(glob("examples/tabletop/session2/*.png"))
images = load_and_preprocess_images(visit_0 + visit_1, image_resolution=256).cuda()

with torch.inference_mode():
    predictions = model(images, num_session_a=len(visit_0))

change_mask = predictions["change_prob"] > 0.5  # (1, N, H, W), one mask per frame
depth = predictions["depth"]                    # camera and depth outputs as in VGGT-Omega
```

## Datasets

Put every dataset under `Data/`; the configs expect the layout below.

| Dataset | Source | Location |
|---|---|---|
| Argos-CD-HSSD, -SceneSmith, -real | [Hugging Face](https://huggingface.co/datasets/MultyXu/Argos-CD) (see its dataset card) | `Data/Argos_CD/{hssd,scenesmith,real}` |
| SceneDiff | [yuqun/SceneDiff](https://huggingface.co/datasets/yuqun/SceneDiff) | `Data/scenediff_data/scenediff_benchmark/` |
| VSCD (two-way labels) | [VSCDdataset/VSCD-appeared-mask-dataset](https://huggingface.co/datasets/VSCDdataset/VSCD-appeared-mask-dataset) | `Data/VSCD_new` |
| VSCD (original benchmark, Tab. 7, 9) | [jiae1234/vscd](https://huggingface.co/datasets/jiae1234/vscd) | `Data/VSCD` |
| PSCD | [terms of use](https://kensakurada.github.io/pscd/term_of_use.html) | `Data/PSCD/1024x224` |
| ChangeSim | [SAMMiCA/ChangeSim](https://github.com/SAMMiCA/ChangeSim) | `Data/ChangeSimData` (with `idx2color.txt`) |
| VL-CMU-CD | [VL-CMU-CD-binary255](https://huggingface.co/datasets/Flourish/VL-CMU-CD/blob/main/VL-CMU-CD-binary255.zip) | `Data/VL-CMU-CD/VL-CMU-CD-binary255` |

Argos-CD downloads as one tar per scene. Download everything first (rerun the same command if
it stops on a network error; it resumes), then extract in place, which deletes the tars:

```bash
hf download MultyXu/Argos-CD --repo-type dataset --local-dir Data/Argos_CD
(cd Data/Argos_CD && find . -name '*.tar' -execdir tar -xf {} \; -delete)
```

To regenerate Argos-CD-HSSD or Argos-CD-SceneSmith, or to render new scenes, use the generation
code in [MIT-SPARK/Argos_CD_HSSD](https://github.com/MIT-SPARK/Argos_CD_HSSD) and
[MIT-SPARK/Argos_CD_SceneSmith](https://github.com/MIT-SPARK/Argos_CD_SceneSmith).

SceneDiff and VSCD ship videos; extract their frames (SceneDiff also needs `ffmpeg` on the `PATH`):

```bash
# SceneDiff: frames and per-frame change masks from the released videos and annotations
python scripts/process_scenediff_data.py --data_root Data/scenediff_data/scenediff_benchmark/data

# VSCD with two-way labels (most configs): frames of both directions of each benchmark pair
hf download VSCDdataset/VSCD-appeared-mask-dataset --repo-type dataset --local-dir Data/VSCD_new
tar -xf Data/VSCD_new/scenes-cd-meta.tar -C Data/VSCD_new   # precomputed view matches
python scripts/extract_vscd_frames.py --data-root Data/VSCD_new --split both --max-dim 512 --both-directions

# Original VSCD benchmark (Tab. 7, 9)
python scripts/extract_vscd_frames.py --data-root Data/VSCD --split both
```

## Evaluation

Each paper table has a config folder with an `eval/` (and `train/`) subfolder; an eval config
points `model.pretrained_checkpoint` at the matching release weights.

| Folder | Paper table |
|---|---|
| `config/argos_foundation_eval.yaml` | Argos-foundation on every benchmark |
| `config/real_world/` | Tab. 2: SceneDiff and Argos-CD-real |
| `config/video_cd/` | Tab. 3: Argos-CD-HSSD, Argos-CD-SceneSmith, VSCD |
| `config/paired_cd/` | Tab. 4: PSCD, ChangeSim (`eval/changesim_no_remove/`), VL-CMU-CD; Tab. 8 |
| `config/ablation_architecture/` | Tab. 5: architecture and backbone ablation |
| `config/vscd_classic/` | Tab. 7 (O-SCD comparison) and Tab. 9 (original VSCD benchmark) |

```bash
# One model
python vggt_omega_training/eval_cd.py --config config/argos_foundation_eval.yaml --no-wandb

# Every eval config of a table, one after another
scripts/run_experiments.sh config/video_cd/eval --mode eval --overrides --no-wandb

# Multi-GPU: each dataset is sharded across GPUs, metrics are identical
torchrun --standalone --nproc_per_node=2 vggt_omega_training/eval_cd.py --config <config>
```

`config/argos_foundation_eval.yaml` evaluates on all nine datasets and stops at the first one it
cannot find; delete entries from its `val_data` to evaluate on the datasets you have.

Metrics are printed and saved to `<output_dir>/eval_metrics.json` per dataset. The paper reports
static IoU, change IoU, their mean (mIoU) and per-image macro F1 (`val_per_image_f1_macro`).
`--save-all-viz` additionally saves a prediction figure per sample.

## Training

Training uses the same configs (`config/<table>/train/`). A train config that produced a released
model is identical to that model's `train_config.yaml`. We log to
[Weights & Biases](https://wandb.ai); pass `--no-wandb` to disable it.

```bash
# Single GPU
python vggt_omega_training/train_cd.py --config config/video_cd/train/argos_argos_cd_hssd.yaml

# Multi-GPU (DDP); the batch size is per GPU and the learning rate is not rescaled
torchrun --standalone --nproc_per_node=2 vggt_omega_training/train_cd.py --config <config>

# Scalar options can be overridden from the command line
python vggt_omega_training/train_cd.py --config <config> --lr 1e-4 --epochs 30
```

To train the foundation model on all datasets:

```bash
python vggt_omega_training/train_cd.py --config config/argos_foundation_train.yaml
```

The released foundation model was warm-started from `argos/synthetic_only` so that the two are
directly comparable; remove `model.pretrained_checkpoint` from the config to train in one pass
from the VGGT-Ω backbone.

Training checkpoints (`ckpt_latest`, `ckpt_best_*`, `ckpt_final`) also hold the optimizer state,
about 3 GB each; the release `model.pt` files hold only the weights (`{"model": ...}`).

The foundation recipe fits a single 32 GB GPU. Each batch mixes paired-image and video datasets
with a varying number of frames, bounded by `max_img_per_gpu`; lower it if you run out of memory.

## Baselines

The baselines are git submodules under `cd_baselines/`, adapted to run through our training and
evaluation pipeline with the same data and metrics. Install the trainable ones (VSCDNet, C-3PO,
CSCDNet, DR-TANet, FC-EF/Siam, RobustSCD) into the same environment:

```bash
scripts/install_baselines.sh   # --no-cuda-ext skips CSCDNet's CUDA extension
```

CSCDNet's extension is built with `nvcc`; if your CUDA toolkit is not in `/usr/local/cuda`, set
`CUDA_HOME` (e.g. `CUDA_HOME=/usr/local/cuda-12.4`) first. The script keeps your torch version.

They are configured like Argos (`config/<table>/{train,eval}/<method>_<dataset>.yaml`):

```bash
python vggt_omega_training/eval_cd.py  --config config/video_cd/eval/vscdnet_argos_cd_hssd.yaml
python vggt_omega_training/train_cd.py --config config/video_cd/train/vscdnet_argos_cd_hssd.yaml
```

- Weights we trained are in `checkpoints/release/baselines/`. Configs that start from the authors'
  released weights expect them in `cd_baselines/<method>/checkpoints/`:

  | File | Download |
  |---|---|
  | `cd_baselines/C-3PO/checkpoints/resnet18_iade_4_deeplabv3_ChangeSim_Binary.pth` | [C-3PO](https://huggingface.co/Flourish/C-3PO/resolve/main/resnet18_iade_4_deeplabv3_ChangeSim_Binary.pth) |
  | `cd_baselines/C-3PO/checkpoints/resnet18_iade_4_deeplabv3_PCD.pth` | [C-3PO](https://huggingface.co/Flourish/C-3PO/resolve/main/resnet18_iade_4_deeplabv3_PCD.pth) |
  | `cd_baselines/C-3PO/checkpoints/vgg16bn_id_4_deeplabv3_VL_CMU_CD.pth` | [C-3PO](https://huggingface.co/Flourish/C-3PO/resolve/main/vgg16bn_id_4_deeplabv3_VL_CMU_CD.pth) |
  | `cd_baselines/RSCD/checkpoints/dinov2.2CrossAttn.CMU.pth` | [RSCD](https://github.com/ChadLin9596/Robust-Scene-Change-Detection/releases/download/v0.0.0/dinov2.2CrossAttn.CMU.pth) |
  | `cd_baselines/RSCD/checkpoints/dinov2.2CrossAttn.PSCD.pth` | [RSCD](https://github.com/ChadLin9596/Robust-Scene-Change-Detection/releases/download/v0.0.0/dinov2.2CrossAttn.PSCD.pth) |

- The CSCDNet weights (except `finetune_real`) were trained with the authors' trainer; their
  folders hold its `train_args.yaml`, and our CSCDNet train configs run the same recipe through
  our pipeline.
- Backbone-swap ablation (Tab. 5): the SAM, DINOv2 and Pi3 variants are Argos's change modules on
  a frozen [SAM](https://github.com/facebookresearch/segment-anything),
  [DINOv2](https://github.com/facebookresearch/dinov2) or [Pi3](https://github.com/yyfz/Pi3)
  backbone. Install them with `scripts/install_baselines.sh --with-backbones` and put
  [`dinov2_vitl14_reg4_pretrain.pth`](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth)
  and Pi3's [`model.safetensors`](https://huggingface.co/yyfz233/Pi3/resolve/main/model.safetensors)
  (saved as `pi3_model.safetensors`) in `checkpoints/backbones/`.
- Coming soon: TERDNet and the training-free baselines (SceneDiff, O-SCD, GeSCF, ZSSCD). Their
  configs and adapters are already in this repository.
- Paired-image baselines on SceneDiff, Argos-CD-real and VSCD pair frames with precomputed SALAD
  view matches (`scenes-cd-meta/`). Recompute them with `scripts/compute_*_view_matches.py` after
  `scripts/install_baselines.sh --with-salad`. SALAD and its DINOv2 backbone download
  their weights to `~/.cache/torch`; set `TORCH_HOME` to put them elsewhere.

## Argos-SLAM

Argos-SLAM combines Argos with [VGGT-SLAM](https://github.com/MIT-SPARK/VGGT-SLAM) for online
change detection and change-aware 4D mapping on a robot (see the
[project page](https://www.multyxu.com/argos/)). Its code is coming soon; until then, we can share
it on request, so please contact the authors.

## License and acknowledgements

The code is released under the [FAIR Noncommercial Research License](LICENSE), inherited from
VGGT-Ω. The VGGT-Ω weights are subject to their own terms on Hugging Face. The Argos-CD dataset is
released under CC BY-NC 4.0; see its dataset card for the HSSD, SceneSmith and SceneDiff terms.

This work builds on [VGGT-Ω](https://github.com/facebookresearch/vggt-omega). Argos-CD-HSSD and
Argos-CD-SceneSmith are rendered from [HSSD](https://3dlg-hcvc.github.io/hssd/) and
[SceneSmith](https://scenesmith.github.io/) scenes, and Argos-CD-real was annotated with a tool
built on the [SceneDiff annotator](https://github.com/yuqunw/scenediff_annotator). We thank the
authors of the baselines we compare with for releasing their code.

## Citation

```bibtex
@article{xu2026argos,
  title   = {Argos: Adapt Rich Geometric Priors for Generalizable Online Scene-Change-Detection},
  author  = {Xu, Ruihan and Yoon, Jiae and Zhou, Kaichen and Kim, Ue-Hwan and Carlone, Luca},
  journal = {arXiv preprint arXiv:2610.10181},
  year    = {2026}
}
```
