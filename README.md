# EyeLiteNet: a carbon-aware lightweight CNN for eye disease classification

Code, patient-level split and result files for the paper
**"EyeLiteNet: A Carbon-Aware Lightweight CNN for Multi-Class Eye Disease Classification from Fundus Images"**
(Diya Patra, Bhawanipur Global Campus, Kolkata, India; Madhurima Paul, Shoolini University).

EyeLiteNet has 372,148 parameters and is trained from scratch (no pretrained weights) on the ODIR-5K fundus images
(8 classes, 6,392 images from 3,358 patients). It is compared with VGG16-BN, ResNet50 and MobileNetV2 trained with
the same recipe. Parameters, FLOPs, CPU/GPU latency and training energy (CodeCarbon) are reported next to accuracy and macro-F1.

## Contents

| Path | What it is |
|---|---|
| `notebooks/01_data_check_and_split.ipynb` | reads the ODIR-5K table, builds the patient-level split, resizes the images to 224x224 |
| `notebooks/02_train_models.ipynb` | trains one model (`ours`, `mobilenetv2`, `resnet50` or `vgg16`) with 3 seeds and measures cost |
| `notebooks/03_results_and_gradcam.ipynb` | final tables, figures, per-class results, Grad-CAM |
| `split/odir_split.csv` | which image belongs to train / val / test (file name, patient ID, class, split) |
| `results/` | per-seed result files (`results_*.json`), summary tables and figures |

## Data

The images are **not** included in this repository. ODIR-5K is publicly available:

- Kaggle copy used in this work: https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k
- Original challenge (ODIR-2019): https://odir2019.grand-challenge.org/

Please read the licence and terms on those pages before using the data. `split/odir_split.csv` lists the image file
names and the split, so that the exact same split can be rebuilt from the downloaded images.

## How to reproduce (Kaggle notebooks, one NVIDIA T4 GPU)

1. Download ODIR-5K and add it as a Kaggle dataset. Open notebook 01, set `BASE` in Cell 1 to the path of your dataset,
   and run all cells. It writes `odir_split.csv`, `X_224.npy`, `y.npy` and `meta.json`. Save these as a new Kaggle dataset.
2. Open notebook 02 and add that dataset as input. Set the accelerator to GPU and Internet to On
   (needed once for `pip install codecarbon`). In Cell 1 use, for each run:

   | `MODEL_NAME` | `EXP` | other settings |
   |---|---|---|
   | `ours` | `final` | `PREPROC="raw"`, `WEIGHT_MODE="sqrt"`, `WIDTH=1.0`, `QUICK_TEST=False` |
   | `mobilenetv2` | `final` | same |
   | `resnet50` | `final` | same |
   | `vgg16` | `final_lr1e4` | same (the learning rate is 1e-4 for VGG16 only, set in the code) |

   Each run trains seeds 42, 43 and 44 and saves results files (`results_*.json`, `summary_*.csv`, predictions).
3. Put the result files of all runs into one folder / Kaggle dataset, add it as input to notebook 03, and run all cells.

## Main settings

AdamW, learning rate 1e-3 (VGG16-BN: 1e-4), weight decay 1e-4, cosine schedule, batch size 32, at most 40 epochs,
early stopping after 8 epochs without improvement of the validation macro-F1, class-weighted cross-entropy with
weights proportional to sqrt(N / (K n_k)), augmentation (flips, rotation up to 30 degrees, brightness/contrast jitter),
input 224x224. Split: patient-level, stratified, 6 folds, seed 42 (4,245 / 1,070 / 1,077 images).

## Software

Python 3.13, PyTorch 2.11 (CUDA), torchvision, scikit-learn, pandas, NumPy, matplotlib, OpenCV, CodeCarbon.
See `requirements.txt`.

## Notes and limitations

Energy values are CodeCarbon estimates (GPU in use, CPU and memory), not wall-meter readings, and CO2 values use an
Indian-grid factor (0.675 kg CO2/kWh, CEA, FY 2025-26), not the unknown location of the servers.
This is research code, not a medical device.

## Citation

Please cite the paper (details to be added after publication).

## Licence

Code: MIT licence (see `LICENSE`). The ODIR-5K data are subject to their own terms.
