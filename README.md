# On the Transferability of Reliability-Guided Logit Purification in Training-Free CLIP Semantic Segmentation

PyTorch implementation of reliability-guided logit refinement for CLIP-based semantic segmentation.

---

## 1. Installation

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

This repository provides the refinement modules and evaluation entry points. It runs on top of a
ReCLIP++ checkout and its released per-dataset weights, which must be obtained separately.

Set the paths before running anything (PowerShell):

```powershell
$env:RECLIPPP_ROOT   = "D:\path\to\patched\reclippp"    # patched ReCLIP++ checkout
$env:RECLIP_UPSTREAM = "D:\path\to\upstream\reclippp"   # unpatched ReCLIP++, for author config lookup
$env:DATA_ROOT       = "D:\path\to\datasets"
$env:CKPT_ROOT       = "D:\path\to\checkpoints"
$env:OUT_ROOT        = "D:\path\to\outputs"
```

Bash equivalent:

```bash
export RECLIPPP_ROOT=/path/to/patched/reclippp
export RECLIP_UPSTREAM=/path/to/upstream/reclippp
export DATA_ROOT=/path/to/datasets
export CKPT_ROOT=/path/to/checkpoints
export OUT_ROOT=/path/to/outputs
```

---

## 2. Files and Dataset

```
CLIP-Refinement-Transferability/
├── src/
│   ├── model.py                 # frozen ReCLIP++ baseline
│   ├── model_sfp_dtlr.py        # URD, PGLP and DTLR
│   ├── preprocess.py            # dataset loaders and class names
│   ├── test_tta.py              # multi-scale / flip evaluation wrapper
│   ├── test_mIoU.py             # mIoU and pixel accuracy
│   └── configs.py               # config merge
├── configs/
│   ├── journal/                 # per-dataset arms: *_base, *_conf, *_ent
│   └── pd_thresholds.yaml       # per-dataset class-retention thresholds
├── data_lists/                  # id lists and class maps
├── scripts/run_eval.py          # run an evaluation arm
├── evaluation/score_arms.py     # compute mIoU and paired-bootstrap intervals
└── docs/reproduction.md         # full run-through
```

Dataset layout, as read by `src/preprocess.py`:

```
$DATA_ROOT/
├── VOC2012/                      # voc
│   ├── JPEGImages/<id>.jpg
│   └── SegmentationClass/<id>.png
│
├── VOC2010/                      # context
│   ├── JPEGImages/<id>.jpg
│   └── SegmentationClassContext/<id>.png
│
├── COCOStuff27/                  # coco27  (loader key: "stuff")
│   ├── images/val2017/<id>.jpg
│   └── annotations/val2017/<id>_27labelTrainIds.png
│
├── ADEChallengeData2016/         # ade20k
│   ├── images/validation/<id>.jpg
│   └── annotations/validation/<id>.png
│
└── CityScapes/                   # cityscapes
    ├── train.txt                 # lines: "<image_path> <label_path>", relative to DATA_ROOT
    ├── val.txt
    ├── leftImg8bit/...
    └── gtFine/...
```

COCO-Stuff-27 uses the 27-class coarse protocol (`_27labelTrainIds.png`) and keeps its own label
convention without zero-label reduction. Cityscapes image/label pairs are read from `train.txt` and
`val.txt`. Class-retention thresholds (`TEST.PD`) are fixed per dataset in the configs.

---

## 3. Evaluation

Replace `voc` with `coco27`, `context`, `cityscapes` or `ade20k` to run another dataset.

### Baseline

```powershell
python scripts\run_eval.py --cfg configs\journal\voc_base.yaml `
    --model RECLIPPP --model_module model.model --scales 1.0
```

### Full Refinement (URD + PGLP + DTLR)

```powershell
python scripts\run_eval.py --cfg configs\journal\voc_conf.yaml `
    --model RECLIPPP --model_module model.model_sfp_dtlr --scales 1.0
```

### Entropy Profile

```powershell
python scripts\run_eval.py --cfg configs\journal\voc_ent.yaml `
    --model RECLIPPP --model_module model.model_sfp_dtlr --scales 1.0
```

### Flip-TTA

```powershell
python scripts\run_eval.py --cfg configs\journal\voc_base.yaml `
    --model RECLIPPP --model_module model.model --scales 1.0 --flip
```

List the files an arm would read, without loading a model:

```powershell
python scripts\run_eval.py --cfg configs\journal\voc_base.yaml --dry_list
```

`run_eval.py` forwards `--help` to the downstream script, so `--cfg` is always required.

### Scoring

```powershell
python evaluation\score_arms.py --dataset voc --cfg configs\journal\voc_base.yaml `
    --base $env:OUT_ROOT\voc_base --arm full=$env:OUT_ROOT\voc_conf --B 10000
```

`--arm NAME=DIR` is repeatable, so several arms can be scored against one baseline:

```powershell
python evaluation\score_arms.py --dataset voc --cfg configs\journal\voc_base.yaml `
    --base $env:OUT_ROOT\voc_base `
    --arm full=$env:OUT_ROOT\voc_conf `
    --arm entropy=$env:OUT_ROOT\voc_ent `
    --arm flip=$env:OUT_ROOT\voc_flip --B 10000
```

For PASCAL Context, pass the official 5,105-id validation list:

```powershell
python evaluation\score_arms.py --dataset context --cfg configs\journal\context_base.yaml `
    --id_list data_lists\context_stdval_5105.txt `
    --base $env:OUT_ROOT\context_base --arm full=$env:OUT_ROOT\context_conf --B 10000
```

See `docs/reproduction.md` for the complete run-through.
