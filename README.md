# On the Transferability of Reliability-Guided Logit Purification in Training-Free CLIP Semantic Segmentation

Code and evaluation protocol for the manuscript of the same title (IEEE Transactions on Consumer
Electronics, submitted). **This is an unpublished manuscript: no DOI, no volume/issue, no page
numbers and no acceptance status are stated anywhere in this repository.**

**Authors (from the manuscript):** Kuan-Hsien Liu, En-Zuo Guo, Tsung-Jung Liu
(corresponding author: Tsung-Jung Liu).
Kuan-Hsien Liu and En-Zuo Guo are with the Department of Computer Science and Information
Engineering, National Taichung University of Science and Technology, Taichung 404336, Taiwan, ROC.
Tsung-Jung Liu is with the Department of Electrical Engineering and the Graduate Institute of
Communication Engineering, National Chung Hsing University, Taichung 402202, Taiwan, ROC.

**Contact e-mail:** `<TO BE FILLED BY THE AUTHOR>`
(The manuscript's author block carries real addresses; they were deliberately **not** copied into
this repository. Fill in whatever address you want to publish.)

**Repository URL:** `<TO BE FILLED BY THE AUTHOR>` · **Archive DOI:** `<TO BE FILLED BY THE AUTHOR>`

---

## Abstract

Training-free logit refinement can improve dense predictions from frozen vision-language models,
but gains obtained with a configuration selected on one dataset may not transfer to others. We
examine a reliability-guided refinement pipeline built from existing test-time operators on a frozen
ReCLIP++-style CLIP segmentation baseline. A single profile selected on PASCAL VOC is evaluated on
five benchmarks (one source and four targets) without target-dataset retuning, while retaining
benchmark-specific evaluation conventions. Under the confidence-gated profile, mIoU improves by 0.55
and 0.35 points on PASCAL VOC and COCO-Stuff-27, but decreases by 6.39, 6.09, and 2.13 points on
PASCAL Context-59, Cityscapes, and ADE20K, respectively. The paired-bootstrap 95% confidence
intervals of these changes exclude zero. Entropy-based gating retains the same transfer pattern,
whereas horizontal flip test-time augmentation yields nonnegative point estimates across all five
benchmarks. Diagnostic analyses reveal dataset-dependent differences in selected-token coverage,
proxy availability, and pixel-level corrections and damage. A post hoc counterfactual decomposition
on PASCAL Context further separates changes associated with class retention from updates to
retained-class logits, without identifying a causal mechanism. These observations motivate explicit
validation of source-selected refinement profiles before claiming benefits in consumer vision
applications.

*(Reproduced from the manuscript; LaTeX markup removed, wording unchanged.)*

---








## Environment setup

Verified environment of the reported runs (also re-read from the live machine on 2026-11-26):

| Component | Version |
|---|---|
| Python | 3.10.19 |
| PyTorch | 2.11.0.dev20260214+cu128 (nightly, CUDA 12.8) |
| torchvision | 0.26.0.dev20260214+cu128 |
| CUDA build / cuDNN | 12.8 / 9.10.2 (build id 91002) |
| GPU | NVIDIA GeForce RTX 5090, 32 GB, driver 617.42 |
| OS | Windows 10 Pro 10.0.19045 |
| OpenAI CLIP | commit `dcba3cb2e2827b402d2701e7e1c7d9fed8a20ef1` |

```

`torch`/`torchvision` are **nightly** wheels: nightly files are withdrawn from the index after some
time, in which case an equivalent build is needed (untested). An RTX 5090 (sm_120) requires a CUDA
12.8 build. See `requirements.txt` for the exact pins and for the provenance caveat (no
requirements file contemporaneous with the original runs exists).

### Installation on top of the upstream baseline

This repository is an **add-on to a user-made checkout of the upstream ReCLIP++ repository**
(<https://github.com/dogehhh/ReCLIP>). `src/` holds the six run-path files of the patched checkout;
`src/upstream/reclippp_4629800_tce.patch` and
`evaluation/snapshot/upstream_patches/` hold the same modifications as patches against the pinned
upstream commits, with a hash verifier. Full instructions: `docs/reproduction.md`.

### Checkpoints are not redistributable

The five baseline checkpoints are the **ReCLIP++ authors' released files**. They are not in this
repository and must not be redistributed from here. Download them from the links in the upstream
ReCLIP++ README and place them under `$CKPT_ROOT`. Expected SHA-256 of the files used for the paper:

| Dataset | File | SHA-256 |
|---|---|---|
| PASCAL VOC | `voc.pth` | `f5e68096ed6ed364ab395c22b116932bc37b5c6d3af8901169b07a6f77faf23b` |
| COCO-Stuff | `coco.pth` | `2c5b55de933df0a7d1a01716c2c55a07e9a954127a0f35934a7667dc24519371` |
| PASCAL Context | `context.pth` | `21d78dc19ff3b8d3527e83da65c04cd9e178ac507712e89d57fc7f2288ba2f97` |
| Cityscapes | `city.pth` | `a7daa5dad6e2f4132e3b9c24fdd8027ef22155b08d1f15295953aa383f7d3399` |
| ADE20K | `ade.pth` | `8b05b8c5f7d93bcb52dac134ea1f58a313421f47474702d3f2e80101e43380d9` |

CLIP text embeddings are also not included; they are generated locally and pinned by SHA-256 in
`docs/reproduction.md`.

---

## Dataset preparation

No dataset, image, ground-truth file or prediction is included. All five benchmarks must be obtained
from their owners under their own terms (Cityscapes forbids redistribution). Only image-id lists and
class-name tables are shipped, in `data_lists/`.

| Dataset | Folder under `$DATA_ROOT` | Evaluated split | Classes | Prune threshold `TEST.PD` | Short side |
|---|---|---|---|---|---|
| PASCAL VOC 2012 | `VOCdevkit/VOC2012/` | `ImageSets/Segmentation/val.txt`, 1,449 images | 20 (background ignored) | 1.0 | 336 |
| COCO-Stuff-27 | `COCOStuff27/` | 5,000 val images, 27-class coarse protocol | 27 | 0.95 | 512 |
| PASCAL Context-59 | `PASCAL VOC/VOC2010/` | **official val list, 5,105 images** (`data_lists/context_stdval_5105.txt`) | 59 (background excluded) | 0.85 | 448 |
| Cityscapes | `CityScapes/` | 500 val images, `gtFine` `labelTrainIds` | 19 | 0.5 | 448 |
| ADE20K | `ADEChallengeData2016/` | 2,000 val images | 150 | 0.5 | 512 |

Long side is capped at 2048; the aspect ratio is preserved; inference runs on the full resized image
with batch size 1, no cropping and no sliding window. VOC mIoU is computed over the 20 foreground
classes with background ignored, so it is **not** comparable to 21-class numbers. COCO-Stuff-27 uses
`REDUCE_ZERO_LABEL: false` (no zero-label reduction); VOC, Context and ADE20K use `true`. The
171-to-27 COCO-Stuff label conversion is not part of this repository (held back for licensing
reasons; see `docs/reproduction.md`).

---




## Reproducibility

* **No parameter is trained.** The segmentation model is frozen; refinement adds no parameters.
* The reported accuracy runs use float32 inference with PyTorch default backend settings
  (matrix-multiplication TF32 off, cuDNN TF32 on); no autocast and no half-precision path.
* Re-runs under the recorded stack reproduced the stored predictions bit-identically on 50 images
  per dataset. Exact bitwise reproduction across other hardware, driver or PyTorch versions is **not**
  guaranteed.
* A CPU smoke test (2 images per dataset) agreed with the stored GPU predictions on 99.987-100% of
  pixels with equal predicted class sets. This is a smoke test, **not** a scientific result.
* `DTLR_STRUCTURE_CLASSES` is **`[]` in every shipped config**. The code default inherited from the
  research tree is the VOC-specific index list `[4, 8, 10]` (bottle / chair / dining table); the
  paper configurations neutralize it, so that VOC-only path is inactive in every reported run. The
  default was left untouched in `src/configs.py` so that the file stays byte-identical to the code
  that produced the numbers.
* Known reproducibility gaps are listed in `docs/reproduction.md` and `MIGRATION_REPORT.md`
  (Context-59 label PNG generation, the COCO-Stuff 171-to-27 conversion table, the final figure and
  per-class table renderers).

## Licensing and third-party material

**No licence has been chosen for this repository.** Until a `LICENSE` file is added, the default is
all rights reserved. Before any publication the following must be settled by the authors:

1. **Upstream ReCLIP++ carries no licence file** at the pinned commits. The upstream code is
   therefore not ours to redistribute. `src/` currently contains the six patched upstream files as a
   local working copy; the publishable form is the patch set under `src/upstream/` and
   `evaluation/snapshot/upstream_patches/`. See `MIGRATION_REPORT.md`.
2. **`src/model_sfp_dtlr.py`** (the refinement module executed in every reported Full run) is
   documented in its own comments as a port of an earlier internal file by another author.
   Redistribution permission was recorded as **pending** as of 2026-11-11. SFP (Jin et al., ICCV
   2025) is MIT-licensed and a comparison found 0 verbatim lines, with about 20 of 672 lines
   following SFP's logic and identifiers; the MIT text is kept at
   `evaluation/snapshot/third_party/SFP_LICENSE` as a precaution. The origin of the earlier internal
   file still needs the authors' confirmation.
3. OpenAI CLIP is MIT-licensed and installed by pip; no CLIP code is included.
4. Datasets, checkpoints, logit caches and prediction stores are not included.

## Citation

The manuscript is **unpublished**. Please cite it as a submitted manuscript and fill in the venue
details yourself once they exist:

```
K.-H. Liu, E.-Z. Guo, and T.-J. Liu,
"On the Transferability of Reliability-Guided Logit Purification in Training-Free
 CLIP Semantic Segmentation,"
manuscript submitted to IEEE Transactions on Consumer Electronics, 2026.
```

Please also cite ReCLIP++, CLIP, the domain transform (Gastal and Oliveira, 2011) and SFP (Jin et
al., 2025), which this work builds on.
