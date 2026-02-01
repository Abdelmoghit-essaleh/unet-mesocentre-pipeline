# 🏥 U-Net Pipeline for Medical Image Segmentation on HPC

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0.1-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> Automated deep learning pipeline for coronary vessel segmentation using U-Net, deployed on **Mésocentre Clermont-Auvergne** HPC infrastructure (NVIDIA H100 GPUs).

## 🎯 Overview

This project implements an end-to-end pipeline for medical image segmentation:
- **U-Net architecture** for coronary vessel segmentation (ARCADE dataset)
- **SLURM automation** for HPC deployment
- **Portable GAN implementation** (AC-GAN for image synthesis)
- **I/O optimization** strategy using SSD scratch storage

## 📊 Key Results

| Environment | GPU | Resolution | Training Time | Dice Score |
|-------------|-----|------------|---------------|------------|
| Local | RTX 3050 (4GB) | 256×256 | ~6h | 0.78 |
| **Mésocentre** | **H100 (96GB)** | **512×512** | **~45min** | **0.84** |

## 🚀 Quick Start

### Local Training

```bash
# Clone and install
git clone https://github.com/Abdelmoghit-essaleh/unet-mesocentre-pipeline.git
cd unet-mesocentre-pipeline
pip install -r requirements.txt

# Train U-Net
cd unet
python train.py --img_size 256 --batch_size 8 --epochs 20
```

### HPC Deployment (Mésocentre)

```bash
# Submit SLURM job
cd unet
sbatch run.sh

# Monitor
squeue -u $USER
```

## 📁 Project Structure

```
unet-mesocentre-pipeline/
├── unet/              # U-Net model (train.py, test.py, run.sh)
├── gans/              # AC-GAN model (acgan.py, run_gan.sh)
├── requirements.txt   # Python dependencies
└── README.md
```

## ⚙️ SLURM Configuration

```bash
#SBATCH --gres=gpu:h100:1      # 1x NVIDIA H100
#SBATCH --cpus-per-task=40     # 40 CPU cores
#SBATCH --partition=gpu
#SBATCH --time=2-00:00:00      # Max 2 days
```

**Optimization**: Dataset copied to local SSD scratch (~3000 MB/s) before training to avoid NFS bottleneck.

## 🧪 Technical Details

- **Loss**: Hybrid BCE + Dice Loss with label masking
- **Preprocessing**: CLAHE enhancement + normalization
- **Framework**: PyTorch 2.0.1 with CUDA 11.8
- **Dataset**: [ARCADE Challenge](https://arcade-challenge.org)

## 🙏 Acknowledgments

- **Supervisors**: Émilie PÉRY, Laurent SARRY
- **Institution**: Université Clermont Auvergne
- **Infrastructure**: Mésocentre Clermont-Auvergne

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 📧 Authors

**Abdelmoghit ESSALEH** · **Soukaina IDIKANE**  
GitHub: [@Abdelmoghit-essaleh](https://github.com/Abdelmoghit-essaleh)
GitHUB: [@idikanesouka97-byte](https://github.com/idikanesouka97-byte)

---

⭐ **Star this repo** if it helped you!
