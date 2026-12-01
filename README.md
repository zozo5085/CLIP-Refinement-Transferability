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
├── VOC2012/                 # JPEGImages/, SegmentationClass/, ImageSets/Segmentation/val.txt
├── VOC2010/                 # PASCAL Context: JPEGImages/, SegmentationClassContext/
├── COCOStuff27/             # images/val2017/, annotations/val2017/<id>_27labelTrainIds.png
├── CityScapes/              # leftImg8bit/{train,train_extra,val}/, gtFine/, gtCoarse/
└── ADEChallengeData2016/    # images/validation/, annotations/validation/
```

## Checkpoints

Download the pretrained checkpoints:

- [ADE20K](https://drive.google.com/file/d/1JrWqxs_7TGqoSq2LsOMq0xe_19fkKrp-/view?usp=sharing)
- [PASCAL VOC](https://drive.google.com/file/d/1UxQY-tpjCLueIyPKIUaqD86qtdeHEWfu/view?usp=sharing)
- [PASCAL Context](https://drive.google.com/file/d/1xB_qEIW4u45OA-niaTE_717r5ZteQFR8/view?usp=drive_link)
- [COCO-Stuff](https://drive.google.com/file/d/1AsFUfLOct2ovsGkGXHkVg0TurtiDO0WA/view?usp=sharing)
- [Cityscapes](https://drive.google.com/file/d/1S46uiuT0XrPO8smdq2yg6dnCe0i5o8TE/view?usp=sharing)

## Inference

Run inference on PASCAL VOC using the following configurations:

```bash
# Baseline
python scripts/run_eval.py --cfg configs/voc_base.yaml

# Confidence-based refinement
python scripts/run_eval.py --cfg configs/voc_conf.yaml

# Entropy-based refinement
python scripts/run_eval.py --cfg configs/voc_ent.yaml

# Flip-TTA
python scripts/run_eval.py --cfg configs/voc_base.yaml --flip
```


## Evaluation

Compute mIoU and paired bootstrap confidence intervals:

```bash
python evaluation/score_arms.py --cfg configs/voc_base.yaml --arm full=configs/voc_conf.yaml --arm entropy=configs/voc_ent.yaml --arm flip=configs/voc_flip.yaml
```


