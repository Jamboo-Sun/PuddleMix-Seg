# PuddleMix-Seg

PuddleMix-Seg is a two-class road-puddle segmentation model. The architecture combines a DDRNet-23-slim backbone with a Puddle Context Pyramid (PCP) and a Lightweight Hybrid Attention Module (LHAM).

## Model

The complete architecture is exposed as `PuddleMixSeg` in [model.py](model.py). Its forward method accepts an RGB tensor shaped `[N, 3, H, W]` with values in [0, 1] and returns a tensor of two-class segmentation logits shaped `[N, 2, H, W]`. Channel 0 represents background and channel 1 represents puddles. The reference input resolution is 400 × 400. The dependency is listed in [requirements.txt](requirements.txt).

## Puddle-1000 grouped split

The [split manifest](data/manifest.csv) records 984 image–mask pairs, their original folders, fold membership, group identifiers and decoded-pixel SHA-256 hashes.

| Split | Image/mask pairs | On road | Off road | Foreground pixels |
|---|---:|---:|---:|---:|
| Train | 626 | 280 | 346 | 2,389,494 |
| Validation | 122 | 14 | 108 | 280,786 |
| Test | 236 | 63 | 173 | 800,066 |
| Total | 984 | 357 | 627 | 3,470,346 |

Download the revised MIX archive from the [AGSENet project](https://github.com/Lyu-Dakang/AGSENet). The manifest field `source_directory` identifies the corresponding `Puddle-1000 Dataset_train` or `Puddle-1000 Dataset_val` directory. Image and mask files share a filename under the respective `images` and `masks` directories. Masks use 0 for background and 1 for puddles.

The split groups images using the original five-predecessor lists, a gap of up to 80 frame numbers between consecutive retained frames within the same road category, and Pearson correlation of at least 0.975 on 64 × 36 grayscale thumbnails. The 12 connected components are assigned intact. We found zero shared groups, identical RGB images or known predecessor links across splits. The available metadata supports grouping by recorded relationships and image similarity. Evaluation on geographically independent routes requires separate collection metadata.

See [group membership](data/groups.csv), [frame associations](data/links.csv), [split verification](data/verification.json) and [attribution](NOTICE.md).
