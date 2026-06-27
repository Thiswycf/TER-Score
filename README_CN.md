# Topology-Weighted Effective Rank: A Zero-Cost Proxy for Training Dynamics Stability in Neural Architecture Search

英文版：[README.md](README.md)

## 摘要

本仓库提供 **Topology-Weighted Effective Rank (TER-Score)** 的实现。TER-Score 是一种用于神经架构搜索（NAS）的免训练 zero-cost 代理指标。它基于 **ER-Score**，通过特征相关矩阵谱的有效秩刻画训练动态稳定性，并进一步为 CNN 有向无环图引入基于 PageRank 的拓扑加权。在代码中，方法名 `ER+PR` 对应论文中的 PageRank 加权 TER-Score 版本。

补充材料：[.PDF_FILE/Supplementary_Material.pdf](.PDF_FILE/Supplementary_Material.pdf)

## 环境安装

发布环境主要基于：

- Python 3.9
- PyTorch 2.0.0 + CUDA 11.7
- torchvision 0.15.1 + CUDA 11.7
- `requirements.txt` 中列出的依赖

安装环境：

```bash
git clone https://github.com/Thiswycf/TER-Score.git
cd TER-Score

conda create -n TER-NAS python=3.9
conda activate TER-NAS

pip install -r requirements.txt
```

如果当前环境无法正确解析 PyTorch CUDA wheel，请先安装与本机 CUDA 运行时匹配的 PyTorch 和 torchvision，再安装 `requirements.txt` 中的其余依赖。

## 数据集下载

CIFAR-10 和 CIFAR-100 会在首次使用时由 torchvision 自动下载。

以下数据集或 benchmark 文件需要手动准备：

| 资源 | 使用位置 | 说明 |
|---|---|---|
| NAS-Bench-201 `.pth` 文件 | `nb201.py`、`SearchSpace/SearchSpace.py` | 运行前需要修改本地 benchmark 路径。 |
| NATS-Bench TSS/SSS 文件 | `nats.py`、`SearchSpace/SearchSpace.py` | 运行前需要修改本地 benchmark 路径。 |
| NAS-Bench-301 文件 | `nb301.py`、`SearchSpace/NB301_DARTS_SearchSpace/api.py`、`SearchSpace/SearchSpace.py` | 运行前需要修改本地 benchmark 和模型路径。 |
| TranNAS-Bench-101 `.pth` 文件 | `tnb101.py` | 运行前需要修改本地 benchmark 路径。 |
| Taskonomy 数据集 | `SearchSpace/TNB_SearchSpace/data/config_depository.py` | TransNAS-Bench-101 任务需要使用。 |
| ImageNet-16-120 | NAS-Bench-201 和 NATS-Bench 实验 | 放到 `foresight/dataset.py` 期望的数据根目录下，或自行修改路径。 |
| ImageNet-1k | `darts_master/cnn/train_imagenet.py` | 使用 `--data` 指定数据集根目录。 |

部分文件包含 `/home/usr_name/data/...` 形式的本机绝对路径。运行完整实验前，请将这些路径替换为你机器上的实际路径。

## 脚本使用方法

运行 shell 脚本前，请根据本机环境修改 GPU 编号、benchmark 路径、数据路径、方法列表和随机种子。命令和脚本中的 `ER+PR` 表示 TER-Score。

### Zero-Cost 指标评估

NAS-Bench-201：

```bash
python nb201.py --gpu 0 --bs 16 --ds cifar10 --nm "ER+PR" --seed 42
```

NATS-Bench：

```bash
python nats.py --gpu 0 --bs 16 --at tss --ds cifar10 --nm "ER+PR" --seed 42
python nats.py --gpu 0 --bs 16 --at sss --ds cifar10 --nm "ER+PR" --seed 42
```

NAS-Bench-301：

```bash
python nb301.py --gpu 0 --bs 16 --nm "ER+PR" --N 10000 --lowest_acc 0 --seed 42
```

TransNAS-Bench-101：

```bash
python tnb101.py --gpu 0 --bs 16 --ss macro --ds jigsaw --nm "ER+PR" --seed 42
python tnb101.py --gpu 0 --bs 16 --ss micro --ds class_object --nm "ER+PR" --seed 42
```

批量运行示例：

```bash
bash scripts/nb201.sh
bash scripts/nb301.sh
bash scripts/tnb101.sh
```

### 进化搜索

```bash
python evolution_search.py --ss nb301 --gpu 0 --nm "ER+PR" --ds cifar10 --bs 16 --seed 42 --log_freq 1 --es_mutat_mode mutation_only
```

批量运行示例：

```bash
bash scripts/evolution_search.sh
```

### 真实训练

CIFAR 训练：

```bash
python darts_master/cnn/train.py \
  --gpu 0 \
  --dataset cifar10 \
  --data /path/to/data \
  --arch "normal=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_3x3',1),('sep_conv_5x5',2),('sep_conv_5x5',2),('sep_conv_3x3',3),('sep_conv_5x5',1),('sep_conv_3x3',4)],reduce=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_3x3',0),('sep_conv_3x3',2),('sep_conv_3x3',0),('sep_conv_5x5',1),('sep_conv_5x5',1),('sep_conv_3x3',4)]" \
  --seed 42
```

ImageNet-1k 训练：

```bash
python darts_master/cnn/train_imagenet.py \
  --gpu 0 \
  --data /path/to/ImageNet1k \
  --arch "normal=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_3x3',1),('sep_conv_5x5',2),('sep_conv_5x5',2),('sep_conv_3x3',3),('sep_conv_5x5',1),('sep_conv_3x3',4)],reduce=[('sep_conv_5x5',0),('sep_conv_5x5',1),('sep_conv_3x3',0),('sep_conv_3x3',2),('sep_conv_3x3',0),('sep_conv_5x5',1),('sep_conv_5x5',1),('sep_conv_3x3',4)]" \
  --seed 42
```

批量运行示例：

```bash
bash scripts/real_train/real_train.sh
bash scripts/real_train/real_train_imagenet.sh
```

## 仓库文件结构

```text
TER-Score/
├── .PDF_FILE/                         # 补充材料
├── ZeroShotProxy/                     # ER-Score、TER-Score 和基线 zero-cost 代理指标
├── SearchSpace/                       # NAS-Bench-201、NAS-Bench-301/DARTS 和 TransNAS-Bench-101 支持
├── darts_master/cnn/                  # DARTS 风格真实训练代码
├── foresight/                         # 数据集和模型工具
├── nas_201_api/                       # NAS-Bench-201 API 工具
├── scripts/                           # 批量运行脚本
├── utils/                             # 结果后处理工具
├── Result/                            # 示例日志、结果和 checkpoint
├── nb201.py                           # NAS-Bench-201 代理指标评估
├── nats.py                            # NATS-Bench 代理指标评估
├── nb301.py                           # NAS-Bench-301 代理指标评估
├── tnb101.py                          # TransNAS-Bench-101 代理指标评估
├── evolution_search.py                # 进化架构搜索
├── requirements.txt                   # Python 依赖
├── README.md                          # 英文文档
├── README_CN.md                       # 中文文档
└── LICENSE                            # MIT License
```

## 引用

如果本仓库对你的研究有帮助，请引用：

```bibtex
@inproceedings{zhang2026ter,
  title={Topology-Weighted Effective Rank: A Zero-Cost Proxy for Training Dynamics Stability in Neural Architecture Search},
  author={Zhang, Haojie and Yang, Yeming and Liu, Songbai and Ma, Lijia and Wong, Ka-Chun and Lin, Qiuzhen},
  booktitle={European Conference on Computer Vision (ECCV)},
  year={2026}
}
```

## 许可证

本项目基于 [MIT License](LICENSE) 开源。

第三方代码、benchmark API、数据集以及预训练或 surrogate benchmark 文件可能受各自许可证和使用条款约束。
