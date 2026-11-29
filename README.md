# On the Transferability of Reliability-Guided Logit Purification in Training-Free CLIP Semantic Segmentation

Kuan-Hsien Liu, En-Zuo Guo, Tsung-Jung Liu (corresponding author: Tsung-Jung Liu).
Kuan-Hsien Liu and En-Zuo Guo are with the Department of Computer Science and Information Engineering, National Taichung University of Science and Technology, Taichung 404336, Taiwan, ROC. Tsung-Jung Liu is with the Department of Electrical Engineering and the Graduate Institute of Communication Engineering, National Chung Hsing University, Taichung 402202, Taiwan, ROC.

Contact e-mail: `<TO BE FILLED BY THE AUTHOR>`

**This manuscript is unpublished. No DOI, volume, issue, page numbers or acceptance status is claimed anywhere in this repository.**

A frozen ReCLIP++-style baseline produces initial logits `L0`. A refinement profile — Unreliable Response Detection (**URD**), Proxy-Guided Logit Purification (**PGLP**) and RGB-guided Domain-Transform Logit Refinement (**DTLR**) — is selected on PASCAL VOC and applied **unchanged** to four target datasets. No model parameter is trained and refinement adds no trainable parameters. The source-selected profile improves PASCAL VOC and COCO-Stuff-27 but **degrades** PASCAL Context-59, Cityscapes and ADE20K.

---

## Installation

Versions below are those of the development environment, confirmed by execution:

| Component | Version |
|---|---|
| Python | 3.10.19 |
| PyTorch | 2.11.0.dev20260214+cu128 |
| CUDA | 12.8 |

```bash
conda create -n rglp python=3.10
conda activate rglp
pip install -r requirements.txt
```

> **UNVERIFIED:** `requirements.txt` is a reconstruction. No dependency file contemporaneous with the reported runs was preserved, so patch-level identity with the environment that produced the paper numbers is **unverified**. These pins are not claimed to have been tested end to end.

This repository provides evaluation entry points over a **patched upstream ReCLIP++ checkout**. Set four environment variables before running anything:

```bash
export RECLIPPP_ROOT=/path/to/patched/reclippp   # patched upstream checkout
export RECLIP_UPSTREAM=/path/to/upstream/reclippp # unpatched upstream, for author config lookup
export DATA_ROOT=/path/to/datasets
export CKPT_ROOT=/path/to/checkpoints
export OUT_ROOT=/path/to/outputs
```

`scripts/run_eval.py` uses `add_help=False` and forwards `--help` to the downstream script, so
`--help` alone prints `[run_eval] --cfg is required`; pass `--cfg` as shown below. The
`evaluation/snapshot/` subtree resolves paths through its own `paths.yaml` instead (copy
`evaluation/snapshot/paths.example.yaml` and edit the roots); see `docs/reproduction.md`.

---

## Dataset

Layouts are taken from the loader in `src/preprocess.py`. They are **not** copied from upstream and differ from it in places.

```
$DATA_ROOT/
├── VOC2012/                      # DATASET.DATAROOT for voc
│   ├── JPEGImages/<id>.jpg
│   └── SegmentationClass/<id>.png
│
├── VOC2010/                      # DATASET.DATAROOT for context
│   ├── JPEGImages/<id>.jpg
│   └── SegmentationClassContext/<id>.png
│
├── COCOStuff27/                  # DATASET.DATAROOT for coco27 (loader key: "stuff")
│   ├── images/val2017/<id>.jpg
│   └── annotations/val2017/<id>_27labelTrainIds.png
│
├── ADEChallengeData2016/         # DATASET.DATAROOT for ade20k
│   ├── images/validation/<id>.jpg
│   └── annotations/validation/<id>.png
│
└── CityScapes/                   # DATASET.DATAROOT for cityscapes
    ├── train.txt                 # lines: "<image_path> <label_path>", relative to DATAROOT
    ├── val.txt
    ├── leftImg8bit/...
    └── gtFine/...
```

Conventions that affect the numbers:

- **COCO-Stuff-27** uses the 27-class coarse protocol (`_27labelTrainIds.png`), not the 171-class setting, and follows its own label convention **without zero-label reduction**.
- **Cityscapes** image/label pairs come from `train.txt` / `val.txt` inside `DATAROOT`; the tree is whatever those lists point to.
- Class-retention thresholds are fixed per dataset in the configs (`TEST.PD`): VOC `1.0`, COCO-Stuff-27 `0.95`, ADE20K `0.5`.

---

## Evaluation

Entry point: `scripts/run_eval.py`, a thin wrapper around `test_tta.py` of the patched upstream checkout. Arm configs are in `configs/journal/`.

| Arm | Config | Model module | Extra flag |
|---|---|---|---|
| Baseline (no refinement) | `<ds>_base.yaml` | `model.model` | — |
| Full refinement (URD+PGLP+DTLR) | `<ds>_conf.yaml` | `model.model_sfp_dtlr` | — |
| Entropy profile | `<ds>_ent.yaml` | `model.model_sfp_dtlr` | — |
| Flip-TTA control | `<ds>_base.yaml` | `model.model` | `--flip` |

`<ds>` is one of `voc`, `coco27`, `context`, `cityscapes`, `ade20k`.

```bash
# Baseline
python scripts/run_eval.py --cfg configs/journal/voc_base.yaml \
    --model RECLIPPP --model_module model.model --scales 1.0

# Full refinement (confidence profile)
python scripts/run_eval.py --cfg configs/journal/voc_conf.yaml \
    --model RECLIPPP --model_module model.model_sfp_dtlr --scales 1.0

# Entropy profile
python scripts/run_eval.py --cfg configs/journal/voc_ent.yaml \
    --model RECLIPPP --model_module model.model_sfp_dtlr --scales 1.0

# Flip-TTA control (parameter-free)
python scripts/run_eval.py --cfg configs/journal/voc_base.yaml \
    --model RECLIPPP --model_module model.model --scales 1.0 --flip
```

List the files an arm would read, without loading a model or using the GPU:

```bash
python scripts/run_eval.py --cfg configs/journal/voc_base.yaml --dry_list
```

Scoring is a separate CPU step: `python evaluation/score_arms.py`.

> **Verification status.** These commands are **CLI-verified**: the entry point, its arguments and every referenced config exist and parse. **Accuracy is NOT verified** — no evaluation run was executed for this repository, so the values below have not been reproduced here.

---

## Results

Reported in the paper (Table III, mIoU in points). `Base` = no refinement; `Full` = confidence profile selected on PASCAL VOC and transferred without target-dataset retuning.

| Dataset | Base | Full |
|---|---:|---:|
| PASCAL VOC | 85.36 | 85.91 |
| COCO-Stuff-27 | 23.88 | 24.23 |
| PASCAL Context-59 | 36.02 | 29.63 |
| Cityscapes | 26.46 | 20.37 |
| ADE20K | 16.43 | 14.30 |

Uncertainty is assessed with paired-bootstrap 95% confidence intervals (B = 10,000); the intervals of the three negative changes exclude zero.

> **These are the values reported in the paper. This repository has not re-run the evaluations; they are not independently verified here.**

---

## Pretrained Weights

The `Base` rows use **author-released** ReCLIP++ checkpoints, one per dataset. They are large and are not distributed in this repository.

| Dataset | Checkpoint | Download |
|---|---|---|
| PASCAL VOC | ReCLIP++ released weight | **TBD — to be confirmed** |
| COCO-Stuff-27 | ReCLIP++ released weight | **TBD — to be confirmed** |
| PASCAL Context-59 | ReCLIP++ released weight | **TBD — to be confirmed** |
| Cityscapes | ReCLIP++ released weight | **TBD — to be confirmed** |
| ADE20K | ReCLIP++ released weight | **TBD — to be confirmed** |

Place them under `$CKPT_ROOT` and point each config's `LOAD_PATH` at them. No URL is given because none has been confirmed; a guessed link must not be substituted.

---

## Reproducibility

- URD, PGLP and DTLR are unmodified; algorithm and parameters are those used for the paper.
- The transferred profile is fixed: `TOP_FRACTION = 1.0` (every candidate passing the reliability gate is retained, so attention-based ranking does not further restrict the selected region) and `λ_p = 0.55`. Do not change these when reproducing the table.
- The paper notes that its final selection step changed only the retained fraction (ρ from 0.75 to 1.0), that earlier values were inherited from a configuration developed on the VOC validation split for which no complete selection record exists, and that **the VOC validation result is therefore not fully independent of parameter development**.
- Not reproducible from this repository, and documented as such: PASCAL Context-59 label-PNG generation, the COCO-Stuff 171→27 conversion tool, and the CLIP text-embedding builders (upstream, pinned by SHA-256 only).
- Full run-through: `docs/reproduction.md`.

---

## Citation

The manuscript is unpublished; citation details will be completed once they exist.

```bibtex
@misc{liu2026transferability,
  title  = {On the Transferability of Reliability-Guided Logit Purification in Training-Free CLIP Semantic Segmentation},
  author = {Liu, Kuan-Hsien and Guo, En-Zuo and Liu, Tsung-Jung},
  note   = {Manuscript under review},
  year   = {2026}
}
```

---

## License

The upstream ReCLIP++ code in `src/` carries **no license at the pinned upstream commits**, and redistribution permission for `src/model_sfp_dtlr.py` is **pending**. No `LICENSE` file is included until both are resolved.
