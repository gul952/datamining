# Dataset licence and attribution

**Dataset:** CrisisMMD v2.0 (multimodal Twitter data from natural disasters: tweet text plus attached images).
**Source:** https://crisisnlp.qcri.org/crisismmd (Hugging Face mirror: `QCRI/CrisisMMD`).
**Licence:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0).

## What this means for this project
- **Non-commercial use only.** This is a university course project (DS311, NUST SEECS).
- **Attribution required.** Cite the dataset paper (below) wherever results are reported.
- **ShareAlike.** Derived dataset artefacts (for example our feature files and label tables) are shared under the same licence.
- **Raw images and tweet text are not redistributed in this repository.** Only derived numerical features, IDs, labels and result tables are committed. Raw images are excluded by `.gitignore`. Users must download the data from the official source.
- Tweets can contain sensitive disaster content. We do not attempt to identify users, and we do not publish raw user handles.

## Citation
Firoj Alam, Ferda Ofli, Muhammad Imran. **CrisisMMD: Multimodal Twitter Datasets from Natural Disasters.** Proceedings of the 12th International AAAI Conference on Web and Social Media (ICWSM), 2018.

## Pretrained models used (frozen, for feature extraction)
- `sentence-transformers/all-mpnet-base-v2` (text embeddings, 768-d)
- CLIP ViT-B/32 image encoder (512-d)
- ResNet-50, ImageNet weights (2048-d, ablation)
Check each model's own licence before reuse outside this course.
