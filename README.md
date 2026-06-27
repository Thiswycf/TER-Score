# Topology-Weighted Effective Rank: A Zero-Cost Proxy for Training Dynamics Stability in Neural Architecture Search

Chinese version: [README_CN.md](README_CN.md)

## Abstract

This repository provides the implementation of **Topology-Weighted Effective Rank (TER-Score)**, a training-free zero-cost proxy for Neural Architecture Search (NAS). TER-Score builds on **ER-Score**, which uses the effective rank of feature correlation spectra to characterize training dynamics stability, and further introduces topology-aware PageRank weighting for CNN directed acyclic graphs. In the code, the internal method name `ER+PR` corresponds to the PageRank-weighted TER-Score variant described in the paper.

Supplementary material: [.PDF_FILE/Supplementary_Material.pdf](.PDF_FILE/Supplementary_Material.pdf)

## Environment Installation

The release environment is based on:

- Python 3.9
- PyTorch 2.0.0 + CUDA 11.7
- torchvision 0.15.1 + CUDA 11.7
- Dependencies listed in `requirements.txt`

Install the environment:

```bash
git clone https://github.com/Thiswycf/TER-Score.git
cd TER-Score

conda create -n TER-NAS python=3.9
conda activate TER-NAS

pip install -r requirements.txt
```

If PyTorch CUDA wheels are not resolved correctly in your environment, install the PyTorch and torchvision versions matching your CUDA runtime first, then install the remaining dependencies from `requirements.txt`.

## Dataset Download

CIFAR-10 and CIFAR-100 are downloaded automatically by torchvision on first use.

The following datasets or benchmark files must be prepared manually:

| Resource | Used By | Notes |
|---|---|---|
| NAS-Bench-201 `.pth` file | `nb201.py`, `SearchSpace/SearchSpace.py` | Edit the local benchmark path before running. |
| NATS-Bench TSS/SSS files | `nats.py`, `SearchSpace/SearchSpace.py` | Edit the local benchmark path before running. |
| NAS-Bench-301 files | `nb301.py`, `SearchSpace/NB301_DARTS_SearchSpace/api.py`, `SearchSpace/SearchSpace.py` | Edit the local benchmark and model paths before running. |
| TranNAS-Bench-101 `.pth` file | `tnb101.py` | Edit the local benchmark path before running. |
| Taskonomy dataset | `SearchSpace/TNB_SearchSpace/data/config_depository.py` | Required for TransNAS-Bench-101 tasks. |
| ImageNet-16-120 | NAS-Bench-201 and NATS-Bench experiments | Place it under the data root expected by `foresight/dataset.py` or update the path. |
| ImageNet-1k | `darts_master/cnn/train_imagenet.py` | Pass the dataset root with `--data`. |

Several files contain local absolute paths such as `/home/usr_name/data/...`. Replace them with paths on your machine before launching full experiments.

## Script Usage

Before running shell scripts, edit GPU ids, benchmark paths, data paths, selected methods, and seeds according to your machine. The method name `ER+PR` in commands and scripts denotes TER-Score.

### Zero-Cost Proxy Evaluation

NAS-Bench-201:

```bash
python nb201.py --gpu 0 --bs 16 --ds cifar10 --nm "ER+PR" --seed 42
```

NATS-Bench:

```bash
python nats.py --gpu 0 --bs 16 --at tss --ds cifar10 --nm "ER+PR" --seed 42
python nats.py --gpu 0 --bs 16 --at sss --ds cifar10 --nm "ER+PR" --seed 42
```

NAS-Bench-301:

```bash
python nb301.py --gpu 0 --bs 16 --nm "ER+PR" --N 10000 --lowest_acc 0 --seed 42
```

TransNAS-Bench-101:

```bash
python tnb101.py --gpu 0 --bs 16 --ss macro --ds jigsaw --nm "ER+PR" --seed 42
python tnb101.py --gpu 0 --bs 16 --ss micro --ds class_object --nm "ER+PR" --seed 42
```

Batch examples:

```bash
bash scripts/nb201.sh
bash scripts/nb301.sh
bash scripts/tnb101.sh
```

### Evolutionary Search

```bash
python evolution_search.py --ss nb301 --gpu 0 --nm "ER+PR" --ds cifar10 --bs 16 --seed 42 --log_freq 1 --es_mutat_mode mutation_only
```

Batch example:

```bash
bash scripts/evolution_search.sh
```

### Full Training

CIFAR training:

```bash
python darts_master/cnn/train.py \
  --gpu 0 \
  --dataset cifar10 \
  --data /path/to/data \
  --arch "normal=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_3x3',1),('sep_conv_5x5',2),('sep_conv_5x5',2),('sep_conv_3x3',3),('sep_conv_5x5',1),('sep_conv_3x3',4)],reduce=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_3x3',0),('sep_conv_3x3',2),('sep_conv_3x3',0),('sep_conv_5x5',1),('sep_conv_5x5',1),('sep_conv_3x3',4)]" \
  --seed 42
```

ImageNet-1k training:

```bash
python darts_master/cnn/train_imagenet.py \
  --gpu 0 \
  --data /path/to/ImageNet1k \
  --arch "normal=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_3x3',1),('sep_conv_5x5',2),('sep_conv_5x5',2),('sep_conv_3x3',3),('sep_conv_5x5',1),('sep_conv_3x3',4)],reduce=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_3x3',0),('sep_conv_3x3',2),('sep_conv_3x3',0),('sep_conv_5x5',1),('sep_conv_5x5',1),('sep_conv_3x3',4)]" \
  --seed 42
```

Batch examples:

```bash
bash scripts/real_train/real_train.sh
bash scripts/real_train/real_train_imagenet.sh
```

## Repository Structure

```text
TER-Score/
├── .PDF_FILE/                         # Supplementary material
├── ZeroShotProxy/                     # ER-Score, TER-Score, and baseline zero-cost proxies
├── SearchSpace/                       # NAS-Bench-201, NAS-Bench-301/DARTS, and TransNAS-Bench-101 support
├── darts_master/cnn/                  # DARTS-style full-training code
├── foresight/                         # Dataset and model utilities
├── nas_201_api/                       # NAS-Bench-201 API utilities
├── scripts/                           # Batch scripts
├── utils/                             # Result post-processing utilities
├── Result/                            # Example logs, results, and checkpoints
├── nb201.py                           # NAS-Bench-201 proxy evaluation
├── nats.py                            # NATS-Bench proxy evaluation
├── nb301.py                           # NAS-Bench-301 proxy evaluation
├── tnb101.py                          # TransNAS-Bench-101 proxy evaluation
├── evolution_search.py                # Evolutionary architecture search
├── requirements.txt                   # Python dependencies
├── README.md                          # English documentation
├── README_CN.md                       # Chinese documentation
└── LICENSE                            # MIT License
```

## Citation

If you find this repository useful, please cite:

```bibtex
@inproceedings{zhang2026ter,
  title={Topology-Weighted Effective Rank: A Zero-Cost Proxy for Training Dynamics Stability in Neural Architecture Search},
  author={Zhang, Haojie and Yang, Yeming and Liu, Songbai and Ma, Lijia and Wong, Ka-Chun and Lin, Qiuzhen},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).

Third-party code, benchmark APIs, datasets, and pretrained or surrogate benchmark files may be subject to their own licenses and terms of use.
