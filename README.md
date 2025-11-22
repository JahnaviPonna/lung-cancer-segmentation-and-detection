# 🫁 Lung Cancer Detection, Segmentation & Symptom-Based Prediction  
A Deep Learning + Machine Learning Hybrid Project

This project combines **lung segmentation**, **lung cancer image classification**, and **symptom-based prediction** into one complete system. It uses both image datasets (CT scans) and a CSV dataset (patient symptoms) to provide multiple ways of analyzing lung cancer risk.

---

# 📁 Project Contents

## **1️⃣ Segmentation (U-Net Model)**  
Located inside:

Segmentation/
└── lung_segmentation/
├── 2d_images/ → CT scan images
├── 2d_masks/ → Ground-truth lung masks
├── segmentation code.ipynb

Performs lung region extraction using the **U-Net architecture**.

---

## **2️⃣ Detection (VGG16 Classification Model)**  
Includes image datasets and code for cancer classification:

Detection/
│
├── train/
│ ├── adenocarcinoma/
│ ├── large.cell.carcinoma/
│ ├── normal/
│ └── squamous.cell.carcinoma/
│
├── valid/
│ ├── adenocarcinoma/
│ ├── large.cell.carcinoma/
│ ├── normal/
│ └── squamous.cell.carcinoma/
│
└── test/
├── adenocarcinoma/
├── large.cell.carcinoma/
├── normal/
└── squamous.cell.carcinoma/

detection code.ipynb
Lung_Cancer_Detection.ipynb


Classifies images into:

- Adenocarcinoma  
- Large Cell Carcinoma  
- Squamous Cell Carcinoma  
- Normal Lung  

---

## **3️⃣ CSV-Based Lung Cancer Prediction (Random Forest)**  
Notebook:

input.ipynb

Contains:

- CSV reading & preprocessing  
- Feature extraction  
- RandomForestClassifier training  
- Accuracy, confusion matrix, classification report  
- Custom patient-testing function for new symptom inputs  

This part predicts lung cancer **based on symptoms**, not images.

---

# 🚀 1. Lung Segmentation (U-Net)

### 🎯 Objective  
To extract lung regions from CT images.

### 🧠 Model Details

- Architecture: **U-Net**  
- Input Size: 256×256×3  
- Loss: Binary Crossentropy  
- Optimizer: Adam  
- Output: Binary lung mask  

### 🛠 Steps

- Load and resize images  
- Normalize  
- Train U-Net for 20 epochs  
- Save model as: `lung_segmentation_model.keras`

### 📈 Results

- Accuracy: **~98%**  
- Loss: **< 0.06**  

---

# 🧬 2. Lung Cancer Classification (VGG16 Transfer Learning)

### 🎯 Objective  
To classify CT scans into cancer categories.

### 🧠 Model Architecture

- Base Model: **VGG16 (ImageNet)**  
- Input: 224×224×3  
- Layers Added:
  - GlobalAveragePooling2D  
  - Dense(256, ReLU)  
  - Dropout(0.5)  
  - Dense(4, Softmax)  

### 📂 Dataset

- Train: **611 images**  
- Validation: **72 images**  
- Test: **315 images**

### ⚙️ Training Settings

- Batch Size: 32  
- Loss: SparseCategoricalCrossentropy  
- Optimizer: Adam  
- Callbacks: EarlyStopping, ModelCheckpoint  
- Saved Model: `lung_detection_model.h5`

---

# 📊 Performance Summary

| Task                    | Accuracy | Notes                                   |
|------------------------|----------|------------------------------------------|
| Segmentation (U-Net)   | ~98%     | Detects lung boundaries very accurately |
| Detection (VGG16)      | High     | Produces strong results with TL         |
| CSV Model (RF)         | Good     | Stable predictions on symptom data      |

---

# 🧪 3. CSV-Based Prediction (Random Forest)

This model predicts lung cancer likelihood using **symptoms**, such as:

- Smoking  
- Yellow Fingers  
- Fatigue  
- Anxiety  
- Coughing  
- Shortness of breath  
- Chest pain  
- Age  
- Chronic disease  
- And others  

### ✔ Functionality Includes:

- Train-test split  
- Training Random Forest  
- Accuracy & classification metrics  
- Custom patient-test function  

You can input symptoms as a list and get:

- Prediction  
- Confidence score  
- Printed summary  

---

# 🖼️ Visual Outputs

### ✔ Segmentation:
- Original CT  
- Ground Truth Mask  
- Predicted Mask  

### ✔ Detection:
- Predicted cancer class  
- Confidence percentages  

---

# ⚙️ Installation

```bash
pip install tensorflow numpy matplotlib scikit-learn tqdm opencv-python pillow pandas
```

# ▶️ How to Run

## Segmentation
```
Open and run: segmentation code.ipynb
```

## Detection
```
Open and run: detection code.ipynb
```

## CSV ML Model
```
Open and run: input.ipynb
```

---

# 📚 Technologies Used

- TensorFlow

- Keras

- Python

- NumPy

- Pandas

- Scikit-Learn

- OpenCV

- Matplotlib

- VGG16 (Transfer Learning)

- U-Net Architecture

- Random Forest

---

# 🛠 Future Enhancements

- Merge segmentation + detection into a single automated pipeline

- Add Grad-CAM heatmaps

- Deploy using Flask or Streamlit

- Convert to ONNX / TFLite

---

# 👩‍💻 Author

Ponna Jahnavi Sushma Priya
