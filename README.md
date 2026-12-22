# Point-Supervised Japanese Fingerspelling Localization via HR-Pro and Contrastive Learning

Official PyTorch implementation of our paper at **ICCV 2025** [1st Multimodal Sign Language Recognition (MSLR) Workshop](https://multimodal-sign-language-recognition.github.io/ICCV-2025/)

This repository presents a point-supervised temporal localization pipeline for Japanese fingerspelling. We enhance [HR-Pro](https://arxiv.org/abs/2308.12608) with three key components:

- A transformer-based encoder ([VideoMAE v2](https://arxiv.org/abs/2303.16727))
- SimCLR-style point-supervised contrastive learning (Point-Sup. CL)
- Joint angle features derived from MediaPipe Hands

## Setup

Requirements: [uv](https://github.com/astral-sh/uv), an NVIDIA GPU with CUDA >= 12.4, and for angle features the system libraries `libegl1` and `libgles2`.

```bash
uv sync
uv run ub-hrpro --help
```

## Usage

The whole pipeline is driven by the `ub-hrpro` command.

```bash
# 1. Data (the dataset is gated: accept its terms on Hugging Face first)
uvx hf auth login
uv run ub-hrpro data download          # -> data/ub-moji/
uv run ub-hrpro data prepare           # ground truth, train/test split, point labels

# 2. Encoder (VideoMAE v2 + point-supervised contrastive learning)
uv run ub-hrpro encoder train          # -> runs/ub-moji/encoder/

# 3. Features
uv run ub-hrpro extract videomae       # -> data/ub-moji/features/videomae/
uv run ub-hrpro extract angle          # -> data/ub-moji/features/angle/

# 4. HR-Pro
uv run ub-hrpro hrpro train            # stage 1, proposals, stage 2
uv run ub-hrpro hrpro eval             # mAP on the test split
```

The pretrained VideoMAE v2 weights and the MediaPipe hand landmarker are downloaded to `weights/` on first use.

`hrpro train --stage 1|2` runs one stage only, and `hrpro eval --stage 1` evaluates the snippet-level model. Training logs are written for TensorBoard (`uv run tensorboard --logdir runs`). Add `--wandb` to the training commands to mirror them to Weights & Biases (`uv sync --extra wandb`).

### Data layout

Every command reads and writes the same directory, `data/<dataset>/`. Select another dataset with `ub-hrpro --dataset <name> ...`.

```
data/<dataset>/
├── annotations.toml        # input: segments per video, in the ub-MOJI format
├── **/<video_id>.mp4       # input: videos, at any depth
├── gt_full.json            # created by `data prepare`
├── split_train.txt         # created by `data prepare`, one video id per line
├── split_test.txt
├── points.csv              # created by `data prepare`
└── features/<name>/<video_id>.npy   # [num_snippets, dim], one snippet per 16 frames

runs/<dataset>/
├── encoder/                # encoder.pth and intermediate checkpoints
└── hrpro/<name>/           # stage{1,2}.pt, proposals, predictions, metrics.json
```

`data prepare` never overwrites existing files unless `--force` is given, so you can supply your own splits or point labels. By default a point label is the central frame of its segment, and the split is random (`--test-ratio`, `--seed`).

Any features stored as `features/<name>/` can be used with `hrpro train --features <name>`. `hrpro.rab_heads` must divide the feature dimension (for the 20-dimensional angle features, add `--set hrpro.rab_heads=4`).

### Configuration

The defaults are the settings of the paper. Print them with `ub-hrpro config`, and change them with a YAML file of the same structure or with single overrides:

```bash
uv run ub-hrpro --config my.yaml hrpro train
uv run ub-hrpro --set encoder.epochs=50 --set encoder.batch_size=4 encoder train
```

## Released checkpoints

Our checkpoints are available on [Hugging Face](https://huggingface.co/kanglabs/ub-hrpro). They expect 46 classes, so use a dataset version from before voiced sounds were added, and the split recorded in the released proposals:

```bash
uvx hf download kanglabs/ub-hrpro --local-dir weights/ub-hrpro
CKPT=weights/ub-hrpro/hrpro/ckpt/ub-moji/HR-Pro

uv run ub-hrpro data download --revision v25.07
uv run ub-hrpro data prepare --split-from $CKPT/stage1/outputs/proposal.json
uv run ub-hrpro extract videomae --checkpoint weights/ub-hrpro/videomae/model.pth
uv run ub-hrpro hrpro eval \
    --stage1-ckpt $CKPT/stage1/models/model1_seed_0.pkl \
    --stage2-ckpt $CKPT/stage2/models/model2_seed_0.pkl
```

## Development

```bash
uv run pytest          # runs the whole pipeline on a tiny synthetic dataset (CPU)
uv run ruff check . && uv run ruff format --check .
```

```
src/ub_hrpro/
├── cli.py, config.py, paths.py, data.py, weights.py
├── encoder/     # VideoMAE v2 and contrastive training
├── features/    # VideoMAE and hand angle feature extraction
└── hrpro/       # two-stage localization and mAP evaluation
```

## Dataset

We have released [**ub-MOJI**](https://huggingface.co/datasets/kanglabs/ub-MOJI), a Japanese fingerspelling video dataset with point-level annotations, available via Hugging Face.

## Results

Localization performance (mean Average Precision across tIoU thresholds) on the [**ub-MOJI**](https://huggingface.co/datasets/kanglabs/ub-MOJI) dataset:


| Model                                 | mAP@0.1–0.5 | mAP@0.3–0.7 | mAP@0.1–0.7 |
|---------------------------------------|------------:|------------:|------------:|
| I3D (RGB + Flow)                      | 57.6%       | 50.8%       | 52.9%       |
| I3D + Angular                         | 90.8%       | **80.4%**   | **84.0%**   |
| VideoMAE v2                           | 62.9%       | 56.5%       | 58.6%       |
| VideoMAE v2 + Point-Sup. CL           | **93.4%**   | 78.9%       | 83.6%       |
| VideoMAE v2 + Point-Sup. CL + Angular | 90.9%       | 79.6%       | 83.7%       |

## Contributing

For questions or collaborations, feel free to open an Issue or Pull Request.

## License

This code is released under the [MIT License](./LICENSE).  
Please refer to the dataset repository for dataset-specific licensing terms.

## Authors

- [Ryota Murai](https://github.com/rmuraix) (Code Owner)
- Naoto Tsuta
- [Duk Shin](https://researchmap.jp/shinduk?lang=en)
- [Yousun Kang](https://researchmap.jp/yskang)

## Citation

```bibtex
@InProceedings{Murai_2025_ICCV,
    author    = {Murai, Ryota and Tsuta, Naoto and Shin, Duk and Kang, Yousun},
    title     = {Point-Supervised Japanese Fingerspelling Localization via HR-Pro and Contrastive Learning},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) Workshops},
    month     = {October},
    year      = {2025},
    pages     = {4975-4982}
    doi       = {10.1109/ICCVW69036.2025.00516},
}
```
