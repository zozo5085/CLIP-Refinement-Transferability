# Third-Party Notices

This repository builds on the following third-party work. Each item keeps its own terms.

1. **ReCLIP++** (<https://github.com/dogehhh/ReCLIP>).
   The baseline model and evaluation code are adapted from ReCLIP++ (upstream commit `4629800`):
   `src/model.py`, `src/configs.py`, `src/preprocess.py`, `src/test_mIoU.py`, `src/test_tta.py` and the patch
   `src/upstream/reclippp_4629800_tce.patch`. The five released checkpoints (`voc.pth`, `coco.pth`,
   `context.pth`, `city.pth`, `ade.pth`) are the ReCLIP++ authors' released weights, unchanged.
   At the time of writing, the ReCLIP++ repository does not state a license.

2. **SFP** (<https://github.com/Kimsure/SFP>), MIT License, Copyright (c) 2025 Shuo Jin.
   The outlier-suppression logic in `src/model_sfp_dtlr.py` follows SFP. License text:
   `third_party/SFP_LICENSE`.

3. **OpenAI CLIP** (<https://github.com/openai/CLIP>), MIT License, Copyright (c) 2021 OpenAI.
   Installed as a dependency. The ViT-B/16 weights are downloaded by the `clip` package, and most tensors
   of the released checkpoints are CLIP ViT-B/16 weights.

4. **Datasets.** PASCAL VOC 2012, PASCAL Context, COCO-Stuff, Cityscapes and ADE20K are not distributed
   here and remain under their own terms. `data_lists/` contains only image-id lists and class-name lists.
