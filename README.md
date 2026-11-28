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

## Method overview

The segmentation model is **frozen** throughout. No parameter is trained, and refinement introduces
no trainable parameters. All operators act on the token-grid logits of the frozen baseline.

### 0. Frozen ReCLIP++ dense prediction

With dense visual features `F` from the frozen CLIP ViT-B/16 image encoder and class-text embeddings
`T = {t_c}`, the similarity logit at location `i` is

```
L_q(c,i) = <f_i, t_c>                                             (1)
```

and bias rectification removes the prompt/position bias `B_p` before decoding:

```
L_0 = D([F, L_q - B_p])                                           (2)
```

where `D` is the inherited decoder. `L_0` in `R^(K x H x W)` is the input to the refinement.

### 1. URD - unreliable response detection

Candidates are ranked by an attention-discrepancy score on the head-averaged self-attention map `A`
of the penultimate CLIP block:

```
s_i = A_cls,i - A_i,i                                             (3)
```

Gating uses the posterior `p(c|i) = softmax(gamma * L_0(:,i))_c`. Two profiles are defined and
**never combined**:

* **Confidence profile** - flag `i` if `max_c p(c|i) < tau_c`.
* **Entropy profile** - flag `i` if the normalized entropy exceeds `tau_u`:

```
H_norm(i) = -(1 / log K) * sum_c p(c|i) * log p(c|i)              (4)
```

```
g_i = 1[max_c p(c|i) < tau_c]     (confidence profile)
g_i = 1[H_norm(i) > tau_u]        (entropy profile)                (5)
```

The unreliable-region mask keeps the top fraction `rho` of gated locations ranked by `s_i`:

```
M_u(i) = 1[ i in Top_rho({ j : g_j = 1 }, s_j) ]                  (6)
```

**At the adopted setting `rho = 1.0` the attention-based ranking does not further restrict `M_u`:**
every candidate that passes the reliability gate is retained, so the selected mask is determined by
the gate alone. The manuscript states this explicitly as a limitation.

### 2. PGLP - proxy-guided logit purification

Proxy sources are non-selected tokens inside a 5x5 window that satisfy the confidence (or entropy)
criterion. Their mean is

```
mu_px(i) = (1 / |P_i|) * sum_{j in P_i} L_0(:,j)                   (7)
```

with a **reliable-neighbor fallback** `mu_nb(i)` computed over non-selected tokens in a 3x3
neighbourhood when `P_i` is empty; if no eligible neighbour exists, `mu_nb(i)` is the zero vector:

```
Lbar(i) = mu_px(i)   if |P_i| > 0
Lbar(i) = mu_nb(i)   otherwise                                     (8)
```

Selected logits are updated by a damped residual correction; locations outside `M_u` are unchanged:

```
L_1 = L_0 + lambda_p * M_u (*) (Lbar - L_0)                        (9)
```

Under the adopted setting (`rho = 1.0`, `tau_p < tau_c`, `tau_u < tau_r`) every non-selected token
already satisfies the proxy criterion, so `tau_p` (and `tau_r` in the entropy profile) does not
affect the results and the 3x3 fallback is never reached. A selected location with zero proxy
support therefore receives the zero target, i.e. `L_1(:,i) = (1 - lambda_p) * L_0(:,i) =
0.45 * L_0(:,i)` at `lambda_p = 0.55`. The zero-support fraction per dataset is in the diagnostics
table below.

### 3. DTLR - RGB-guided domain-transform refinement

An edge-aware domain-transform operator `Phi_DT(.|I)` guided by the input image refines the logits,
again restricted to `M_u`:

```
L_2 = L_1 + lambda_d * M_u (*) [ Phi_DT(L_1 | I) - L_1 ]           (10)
```

Fixed operator configuration in every experiment: guide image resized to the token grid, min-max
normalized, spatial scale `2.3 x` grid width, range scale `1.50`, one filter iteration (horizontal
and vertical pass).

```
L_final = L_2   with DTLR
L_final = L_1   without DTLR                                       (11)
```

### 4. Inherited class retention and decoding

Before the final prediction, the **inherited PD procedure** determines the class-retention set from
peak class probabilities on the token grid (softmax of logits scaled by 10); logits of unretained
classes are set to `-100`. The result is resized bilinearly per the baseline protocol, then softmax
and class-wise argmax:

```
Yhat(x) = argmax_c [ D_PD(L_final) ]_{c,x}                         (12)
```

All quantities in the class-retention step are computed in single precision. With the inherited VOC
threshold `PD = 1.0`, a class is retained only if its peak softmax probability evaluates to exactly
`1` in float32; on VOC, Base and Full retain identical sets (3,071 image-class pairs) and 2 of 1,449
images retain no class in either arm.

### Source-selected profile (fixed on PASCAL VOC, unchanged thereafter)

| Stage | Configuration |
|---|---|
| URD | `gamma = 10`, `tau_c = 0.97`, `tau_u = 0.0745`, `rho = 1.0` |
| PGLP | `tau_p = 0.95`, `tau_r = 0.1154`, `lambda_p = 0.55`, neighbour 3x3, proxy 5x5 |
| DTLR | `lambda_d = 1.0`, `sigma_s = 2.3 W`, `sigma_r = 1.50`, 1 iteration |

The proxy-vs-neighbour blend weight is fixed at 1.0, so `Lbar(i) = mu_px(i)` whenever `|P_i| > 0`.
In this repository these values live in `configs/frozen_profile.yaml` and are repeated identically
in every `configs/*_full.yaml`; the entropy profile is `configs/journal/<ds>_ent.yaml`
(`ENTROPY_GATE: true`, same `rho`, same thresholds).

---

## Experimental results

Cross-dataset transfer of the VOC-selected refinement profile, mIoU in points. Parenthesised values
are changes from the corresponding same-dataset baseline, computed from unrounded values.

| Method | VOC | COCO-27 | Context | Cityscapes | ADE20K |
|---|---|---|---|---|---|
| No refinement (Base) | 85.36 | 23.88 | 36.02 | 26.46 | 16.43 |
| Confidence profile (Full) | 85.91 (+0.55) | 24.23 (+0.35) | 29.63 (-6.39) | 20.37 (-6.09) | 14.30 (-2.13) |
| Entropy profile | 85.90 (+0.54) | 24.29 (+0.40) | 30.90 (-5.13) | 20.82 (-5.64) | 14.69 (-1.74) |
| Flip-TTA (control) | 86.01 (+0.65) | 24.46 (+0.58) | 36.64 (+0.62) | 27.07 (+0.62) | 16.54 (+0.10) |

**Negative transfer.** Under the fixed source-selected confidence profile, PASCAL VOC and
COCO-Stuff-27 improve by 0.55 and 0.35 mIoU points, while PASCAL Context-59, Cityscapes and ADE20K
**decrease** by 6.39, 6.09 and 2.13 points. **The 95% paired-bootstrap confidence intervals of all
three negative changes exclude zero**, as do those of the two positive changes - all five paired
Base-Full differences have intervals excluding zero:

| Dataset | Full - Base (points) | 95% CI (paired bootstrap, B = 10,000) |
|---|---|---|
| PASCAL VOC (K=20, N=1449) | +0.55 | [+0.29, +0.83] |
| COCO-Stuff-27 (K=27, N=5000) | +0.35 | [+0.22, +0.48] |
| PASCAL Context-59 (K=59, N=5105) | -6.39 | [-6.83, -5.93] |
| Cityscapes (K=19, N=500) | -6.09 | [-7.00, -5.26] |
| ADE20K (K=150, N=2000) | -2.13 | [-2.55, -1.62] |

This is **not** a "mixed result": the direction of the effect reverses by dataset, and the negative
changes are statistically resolved at the stated level. The entropy-gated profile keeps the same
sign pattern with smaller negative magnitudes, so changing the reliability criterion alone does not
remove the negative transfer. Parameter-free horizontal Flip-TTA gives nonnegative point estimates
on all five benchmarks (ADE20K +0.10 with an interval spanning zero).

Confidence intervals for the Base-Full contrasts use B = 10,000 paired image-bootstrap replicates;
the entropy-profile and Flip-TTA controls use B = 2,000. Intervals are percentile intervals and are
**not** adjusted for multiple comparisons.

### Component ablation (mIoU %)

| Configuration | URD | PGLP | DTLR | VOC | COCO-27 | Context | City. | ADE20K |
|---|---|---|---|---|---|---|---|---|
| Base | | | | 85.36 | 23.88 | 36.02 | 26.46 | 16.43 |
| PGLP only | yes | yes | | 85.69 | 24.27 | --- | 23.75 | 15.04 |
| DTLR only | yes | | yes | 85.86 | 24.43 | --- | 22.12 | 15.35 |
| Full | yes | yes | yes | **85.91** | 24.23 | 29.63 | 20.37 | 14.30 |

All refinement configurations retain URD. Dashes are configurations that were **not evaluated**:
**single-stage results for PASCAL Context are not reported**, and the **ADE20K single-stage
configurations are exploratory pending configuration verification**.

### Diagnostics for the transferred confidence profile

| Dataset | Full mIoU (%) | Coverage (%) | Zero-support (%) | Corrected (M px) | Damaged (M px) |
|---|---|---|---|---|---|
| VOC | 85.91 | 34.64 | 1.05 | 0.53 | 0.33 |
| COCO-27 | 24.23 | 52.63 | 12.72 | 77.03 | 56.71 |
| Context-59 | 29.63 | 79.36 | 47.89 | 63.33 | 98.84 |
| Cityscapes | 20.37 | 83.05 | 30.98 | 103.64 | 133.34 |
| ADE20K | 14.30 | 62.26 | 30.07 | 27.07 | 36.87 |

Coverage = percentage of selected tokens. Zero-support = selected tokens without a valid proxy
source. Corrected / Damaged = valid pixels changing from incorrect to correct and from correct to
incorrect. All statistics are descriptive; absolute pixel counts also depend on image count and
resolution and must not be compared across datasets without accounting for that.

### Post hoc counterfactual class-keep decomposition (official PASCAL Context-59 val, 5,105 images)

| Contrast | mIoU | PA |
|---|---|---|
| Total change (Full - Base) | -6.39 [-6.83, -5.93] | -4.24 [-4.60, -3.89] |
| Class set only | -3.07 [-3.46, -2.67] | -2.55 [-2.85, -2.27] |
| Retained-class logits only | -4.52 [-4.86, -4.19] | -2.34 [-2.64, -2.05] |
| Interaction | +1.21 [+0.96, +1.45] | +0.66 [+0.47, +0.85] |
| Class deletion (Shapley) | -2.47 [-2.77, -2.14] | -2.23 [-2.46, -2.00] |
| Retained-class updates (Shapley) | -3.92 [-4.18, -3.66] | -2.01 [-2.27, -1.77] |
| Deletion share of total | 38.6% [35.2, 41.7] | 52.5% [48.8, 56.2] |

Points, 95% CI, B = 10,000, **exploratory**. Class deletion accounts for 2.47 points (38.6%) of the
loss and retained-class logit updates for 3.92 points (61.4%) under the specified Shapley
convention, so class deletion alone does not explain the degradation. This is a counterfactual
*decoding* decomposition on cached logits, not a causal attribution to individual modules, and not
a retrained or deployable model.

### Computational cost

Measured on one NVIDIA GeForce RTX 5090 (32 GB), nominal FP32, batch size 1, **100 timed images per
dataset, 20 warm-up images, five repeats**; matrix-multiplication TF32 off, cuDNN TF32 on. Full
requires 25.10-64.23 ms/image against 17.32-55.06 ms/image for Base, i.e. **+7.78 to +9.17 ms/image
(16.7%-44.9%)**, with peak allocated memory changing by 1-13 MiB and **zero additional parameters**.
Flip-TTA roughly doubles baseline latency. Two configurations exceeded the planned 5% repeat-to-
repeat variability threshold, and the PASCAL Context timing cohort came from an earlier
non-standard image list. These numbers characterize this research implementation only; they do not
establish real-time or consumer-device performance.

### What these results do not show

The manuscript is explicit, and so is this repository: the study evaluates the transfer of one
complete fixed profile under inherited protocols with one baseline family and one source dataset.
Label spaces, baseline checkpoints, class-retention thresholds and evaluation conventions co-vary
with dataset identity, so **no unique cause of the negative transfer is isolated**. Class-level
comparisons, class-deletion diagnostics and the counterfactual decoding analyses are
**exploratory**, uncorrected for multiple comparisons, and post hoc arms are not independently
validated methods.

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
pip install --pre torch==2.11.0.dev20260214+cu128 torchvision==0.26.0.dev20260214+cu128 \
    --index-url https://download.pytorch.org/whl/nightly/cu128
pip install -r requirements.txt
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

## Evaluation commands

All commands are run from the repository root. Set `RECLIPPP_ROOT` (the patched upstream checkout),
`DATA_ROOT`, `CKPT_ROOT` and `OUT_ROOT` first; configs carry only `${DATA_ROOT}`, `${CKPT_ROOT}`,
`${OUT_ROOT}`, `${PKG_ROOT}`, `${WORK_ROOT}` placeholders in their path-valued keys and are filled
into `$OUT_ROOT/_rendered_configs/` at run time.

```
# Base (frozen ReCLIP++) and Full (URD -> PGLP -> DTLR), <ds> = voc | coco27 | ade20k
python scripts/run_eval.py --cfg configs/<ds>_base.yaml --model RECLIPPP --model_module model.model          --scales 1.0
python scripts/run_eval.py --cfg configs/<ds>_full.yaml --model RECLIPPP --model_module model.model_sfp_dtlr --scales 1.0

# Cityscapes (labels re-derived from gtFine)
python scripts/run_eval.py --cfg configs/cityscapes_base.yaml --city_labels gtFine --model RECLIPPP --model_module model.model          --scales 1.0
python scripts/run_eval.py --cfg configs/cityscapes_full.yaml --city_labels gtFine --model RECLIPPP --model_module model.model_sfp_dtlr --scales 1.0

# PASCAL Context-59, official 5,105-image val list (list SHA-256 is checked)
python scripts/ctx_stdval_fwd.py --cfg configs/context_base.yaml --list_sha256 f75bb12b33519c7fc435dd52153a9a6e08d3aab457c61a9ebe03291381eaf427 --model RECLIPPP --model_module model.model          --scales 1.0
python scripts/ctx_stdval_fwd.py --cfg configs/context_full.yaml --list_sha256 f75bb12b33519c7fc435dd52153a9a6e08d3aab457c61a9ebe03291381eaf427 --model RECLIPPP --model_module model.model_sfp_dtlr --scales 1.0

# Entropy profile (Table: "Entropy profile" row) and Flip-TTA control
python scripts/run_eval.py --cfg configs/journal/<ds>_ent.yaml --model RECLIPPP --model_module model.model_sfp_dtlr --scales 1.0
python scripts/run_eval.py --cfg configs/<ds>_base.yaml        --model RECLIPPP --model_module model.model          --scales 1.0 --flip

# Scoring: mIoU, pixel accuracy, paired image bootstrap (CPU only; the script hides the GPU itself)
python evaluation/score_arms.py --dataset voc --cfg configs/voc_base.yaml --base "$OUT_ROOT/voc/base" --arm "full=$OUT_ROOT/voc/full" --out "$OUT_ROOT/score/voc"
# Context: official list + alphabetical-to-official class remap, no --cfg
python evaluation/score_arms.py --dataset context --id_list data_lists/context_stdval_5105.txt --remap context_alpha_to_h1 --base "$OUT_ROOT/context/base" --arm "full=$OUT_ROOT/context/full" --out "$OUT_ROOT/score/context"
```

The mIoU printed by the runner is **not** the reported Context number (the model predicts in
alphabetical class order); always use the scorer with `--remap context_alpha_to_h1` for Context.
Component ablations use `--sfp_disable {dtlr,proxy,cpsfp}`. Per-dataset commands, the diagnostics,
the counterfactual decomposition and the efficiency profiling are in `docs/reproduction.md`.

---

## Repository layout

```
configs/            10 dataset configs (<ds>_{base,full}.yaml), frozen_profile.yaml, pd_thresholds.yaml,
                    frozen_profile.json, journal/ (entropy profile, exploratory scope/placement
                    controls, VOC source-dev arms, official-Context stdval configs)
data_lists/         official Context-59 val id list (5,105), official 59-class name table,
                    alphabetical-to-official class map, list hashes
src/                the six run-path files of the patched upstream checkout:
                    model.py, model_sfp_dtlr.py, preprocess.py, test_mIoU.py, configs.py, test_tta.py
                    upstream/ : patch against the pinned upstream commit
scripts/            forward-pass wrappers (GPU): run_eval.py, ctx_stdval_fwd.py,
                    prepare_eval_inputs.py, make_stuff27_text_weight.py, pkg_paths.py
evaluation/         score_arms.py (mIoU, pixel accuracy, paired bootstrap, randomization test)
                    snapshot/ : the fuller reproducibility snapshot - analysis, counterfactual,
                    efficiency and figure/table code, its own configs and upstream patch verifier
docs/               reproduction.md (full run-through)
```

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
