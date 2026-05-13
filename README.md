# CIFAR-10 Classification Project

## Project Structure

```
cifar10_project/
├── main.py            ← Entry point
├── config.py          ← All hyperparameters
├── data_loader.py     ← Req 1: Dataset, preprocessing, augmentation, splitting
├── model.py           ← Req 2: Backbone selection + hyperparameter table
├── approach1_ml.py    ← Req 3 Approach 1: CNN features → SVM / LR
├── approach2_e2e.py   ← Req 3 Approach 2: End-to-End fine-tuning
├── analysis.py        ← Req 4: Comparative analysis + conclusion
├── requirements.txt
└── README.md
```

## 1. Data Setup

```
cifar10_project/
└── data/
    ├── train/          ← all 50 000 PNG files (1.png … 50000.png)
    └── trainLabels.csv
```
## 2. Python Environment

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## 3. GPU Setup (NVIDIA)

### Step 1 – Install CUDA + cuDNN (if not already installed)

TensorFlow 2.12+ requires:
- CUDA 11.8
- cuDNN 8.6

Download from: https://developer.nvidia.com/cuda-11-8-0-download-archive

Or use conda (easiest):
```bash
conda install -c conda-forge cudatoolkit=11.8 cudnn=8.6
```

### Step 2 – Install TensorFlow with GPU support
```bash
pip install tensorflow[and-cuda]   # TF 2.13+ bundles CUDA automatically
```

### Step 3 – Verify GPU is detected
```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```
Expected output: `[PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]`

### Step 4 – (Optional) Enable memory growth to avoid OOM crashes
Add this to the top of `main.py` if you get out-of-memory errors:
```python
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    tf.config.experimental.set_memory_growth(gpus[0], True)
```

## 4. Running the Project

```bash
# Full run (both approaches)
python main.py

# Custom data paths
python main.py --data_dir path/to/train --labels_csv path/to/trainLabels.csv

# Fewer epochs for quick test
python main.py --epochs 5

# Skip Approach 1 (SVM/LR) for speed
python main.py --skip_approach1
```

## 5. Outputs

All results are saved in `outputs/`:

| File | Description |
|------|-------------|
| `cm_Approach1_SVM.png` | Confusion matrix – Approach 1 SVM |
| `cm_Approach1_LR.png`  | Confusion matrix – Approach 1 LR  |
| `cm_Approach2_E2E.png` | Confusion matrix – Approach 2 E2E |
| `learning_curves_E2E.png` | Train/val loss & accuracy curves |
| `metric_comparison.png`   | Bar chart comparing all metrics   |
| `training_time_comparison.png` | Training time bar chart      |

Best model checkpoint: `checkpoints/e2e_best.keras`

## 6. Configuration

Edit `config.py` to change:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `BACKBONE` | `MobileNetV1` | Change to `ResNet50`, `VGG16`, or `EfficientNetB0` |
| `EPOCHS` | `15` | Number of training epochs |
| `BATCH_SIZE` | `32` | Increase to 64/128 if you have >8 GB VRAM |
| `LEARNING_RATE` | `1e-4` | Adam LR for warm-up phase |
| `FINE_TUNE_LR` | `1e-5` | Adam LR for fine-tuning phase |
| `SVM_KERNEL` | `linear` | SVM kernel type |

## 7. Tips for Faster Training on GPU

- Increase `BATCH_SIZE` to 64 or 128 (uses more VRAM but faster per epoch)
- Set `IMG_SIZE = (96, 96)` in `config.py` for much faster feature extraction
  (slight accuracy drop)
- Approach 1 (SVM) can be very slow on 50k samples — use `--skip_approach1`
  and compare only LR vs E2E if time is limited

## Architecture Reference

**MobileNetV1** (default backbone):  
Howard et al. (2017) — *MobileNets: Efficient Convolutional Neural Networks
for Mobile Vision Applications*. arXiv:1704.04861.  
Key idea: depthwise separable convolutions reduce computation by ~8–9× vs
standard convolutions while retaining accuracy on ImageNet.
