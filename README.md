# On the Transferability of Reliability-Guided Logit Purification in Training-Free CLIP Semantic Segmentation

This repository provides the PyTorch implementation of reliability-guided logit refinement for training-free CLIP semantic segmentation. We evaluate the transferability of a source-selected refinement profile across five datasets using a frozen ReCLIP++ baseline.

## Installation

We use Python 3.10 and PyTorch 2.11 nightly with CUDA 12.8.

Install the required packages:

```bash
pip install -r requirements.txt
```

This repository builds on [ReCLIP++](https://github.com/dogehhh/ReCLIP) and uses its released pretrained weights. Please download the corresponding checkpoints and configure the required paths.

```powershell
$env:RECLIPPP_ROOT   = "D:\path\to\patched\reclippp"
$env:RECLIP_UPSTREAM = "D:\path\to\upstream\reclippp"
$env:DATA_ROOT       = "D:\path\to\datasets"
$env:CKPT_ROOT       = "D:\path\to\checkpoints"
$env:OUT_ROOT        = "D:\path\to\outputs"
```

## Data Preparation

Organize the datasets as follows:

```text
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
│   ├── train.txt
│   ├── val.txt
│   ├── leftImg8bit/{train,val}/
│   └── gtFine/{train,val}/
└── coco_stuff164k/
    ├── images/{train2017,val2017}/
    └── annotations/{train2017,val2017}/
```

## Inference

Run inference on PASCAL VOC using the following configurations:

```bash
# Baseline
python scripts/run_eval.py --cfg configs/journal/voc_base.yaml

# Confidence-based refinement
python scripts/run_eval.py --cfg configs/journal/voc_conf.yaml

# Entropy-based refinement
python scripts/run_eval.py --cfg configs/journal/voc_ent.yaml

# Flip-TTA
python scripts/run_eval.py --cfg configs/journal/voc_base.yaml --flip
```

