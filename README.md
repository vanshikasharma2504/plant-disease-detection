# 🌿 Plant Disease Detection System

A deep learning project that identifies plant diseases from leaf images, enabling early detection and supporting precision agriculture.

**Tech stack:** Python · TensorFlow / Keras · OpenCV · NumPy · scikit-learn · Matplotlib / Seaborn

---

## Overview

Crop diseases cause large yield losses, and early identification is key to controlling them. This project builds an image-classification pipeline that takes a photo of a leaf and predicts the crop and the disease (or that the leaf is healthy).

Two approaches are trained and compared:

| Model | Description |
|---|---|
| **Custom CNN** | 4 convolutional blocks (Conv → BatchNorm → Conv → MaxPool → Dropout), Global Average Pooling, dense head |
| **MobileNetV2 (transfer learning)** | ImageNet-pretrained MobileNetV2 used as a feature extractor, then fine-tuned on the last 40 layers |

## Dataset

**PlantVillage Dataset** — [kaggle.com/datasets/abdallahalidev/plantvillage-dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)

- 54,000+ RGB leaf images (`color` folder)
- 38 classes across 14 crops (Apple, Corn, Grape, Potato, Tomato, Pepper, and more), covering healthy and diseased leaves
- Split: 80% train · 10% validation · 10% test

## Pipeline

1. **Exploratory data analysis** — class distribution and sample images (read with OpenCV)
2. **Preprocessing**
   - Resizing: 256×256 → 128×128
   - Normalization: pixel values scaled to [0, 1] (CNN) or [-1, 1] (MobileNetV2)
   - Data augmentation: random flips, rotation, zoom and contrast to improve generalization
3. **Training** — Adam optimizer, sparse categorical cross-entropy, EarlyStopping, ReduceLROnPlateau and ModelCheckpoint callbacks
4. **Evaluation** — accuracy/loss curves, test accuracy, per-class classification report and confusion matrix
5. **Inference** — predict the disease for any single leaf image with top-3 confidence scores

## Results

| Model | Test accuracy |
|---|---|
| Custom CNN | _add after running_ |
| MobileNetV2 (transfer learning) | _add after running_ |

## How to run

### On Kaggle (recommended, free GPU)
1. Create a new Kaggle notebook and go to **File → Import Notebook**, then import `plant_disease_detection.ipynb`.
2. Click **Add Input** and add the **PlantVillage Dataset** (by abdallahalidev).
3. Under **Settings → Accelerator**, choose a GPU.
4. Click **Run All**.

### Locally
```bash
pip install -r requirements.txt
# Download the dataset from Kaggle and set DATA_DIR in the notebook to the "color" folder
jupyter notebook plant_disease_detection.ipynb
```

### Predict on your own image
After training, the notebook saves `plant_disease_model.keras` and `class_names.json`. Then:
```bash
python predict.py path/to/leaf.jpg
```

## Project structure
```
├── plant_disease_detection.ipynb   # full pipeline: EDA, preprocessing, CNN, transfer learning, evaluation
├── predict.py                      # command-line prediction using the saved model
├── requirements.txt
└── README.md
```

## Future work
- Grad-CAM heatmaps to show which part of the leaf drove the prediction
- A Streamlit web app for uploading leaf photos
- Testing on real field images, which have more background noise than PlantVillage

## Author
**Anushika Malviya** — Integrated M.Tech CSE (Computational & Data Science), VIT Bhopal
