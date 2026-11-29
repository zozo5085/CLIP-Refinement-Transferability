# On the Transferability of Reliability-Guided Logit Purification in Training-Free CLIP Semantic Segmentation

This repository provides the PyTorch implementation of reliability-guided logit refinement for training-free CLIP semantic segmentation.

The evaluation uses a frozen ReCLIP++ baseline and studies the transfer of a source-selected refinement profile across five datasets.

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

Dataset structure:

$DATA_ROOT/
    ├── VOCdevkit/
    │   ├── VOC2012/
    │   │   ├── JPEGImages/
    │   │   ├── SegmentationClass/
    │   │   └── ImageSets/Segmentation/
    │   └── VOC2010/
    │       ├── JPEGImages/
    │       ├── SegmentationClassContext/
    │       └── ImageSets/SegmentationContext/
    ├── ADEChallengeData2016/
    │   ├── images/{training,validation}/
    │   └── annotations/{training,validation}/
    ├── cityscapes/
    │   ├── leftImg8bit/{train,val}/
    │   └── gtFine/{train,val}/
    └── coco_stuff164k/
        ├── images/{train2017,val2017}/
        └── annotations/{train2017,val2017}/


# Baseline
python scripts/run_eval.py --cfg configs/journal/voc_base.yaml

# Confidence
python scripts/run_eval.py --cfg configs/journal/voc_conf.yaml

# Entropy
python scripts/run_eval.py --cfg configs/journal/voc_ent.yaml

# Flip-TTA
python scripts/run_eval.py --cfg configs/journal/voc_base.yaml --flip

