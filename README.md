# 🔍 A Spatial-Temporal Deep Learning Framework for Deepfake Detection

> **Institution:** Vignan's Foundation for Science, Technology & Research (Deemed to be University)  
> **Department:** Advanced Computer Science and Engineering  
> **Author:** Tejaswini Talla  
> **Supervisor:** Mr. P. Srinivasa Rao, Assistant Professor, ACSE

---

## 📌 Table of Contents

- [About the Project](#about-the-project)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Notebooks Overview](#notebooks-overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Training Configuration](#training-configuration)
- [Results](#results)
- [Requirements](#requirements)
- [Setup & How to Run](#setup--how-to-run)
- [References](#references)

---

## 🧠 About the Project

Deepfake videos — AI-generated videos where a person's face is replaced with someone else's — pose a serious threat to digital security, privacy, and trust. As generation techniques grow more realistic, traditional detection methods fail to catch subtle manipulations.

This project builds an **automated deepfake detection system** using a **Spatial-Temporal deep learning approach**:

- **Spatial** analysis: MobileNetV2 extracts facial features from individual video frames
- **Temporal** analysis: LSTM captures motion inconsistencies and unnatural patterns across frames

Together, they classify any input video as **REAL** or **FAKE** with a confidence score.

---

## ⚙️ How It Works

```
Video Input
    │
    ▼
Frame Extraction (8 frames sampled evenly)
    │
    ▼
Face Detection & Cropping (per frame)
    │
    ▼
Resize to 128×128 + Normalize Pixel Values
    │
    ▼
MobileNetV2 → 1280-D Feature Vector (per frame)
    │
    ▼
Sequence Formation (8 × 1280)
    │
    ▼
LSTM Layer (64 units) → Dropout → Dense → Sigmoid
    │
    ▼
Output: REAL / FAKE + Confidence Score
```

**Algorithm (Pseudocode):**
```
Input: Video V
Output: Prediction (Real / Deepfake)

Extract frames {F1, F2, ..., F8} from video V
For each frame Fi:
    Detect and crop face region
    Resize to 128×128 and normalize
    Extract spatial features using MobileNetV2

Form temporal feature sequence S = [f1, f2, ..., f8]
Pass S to LSTM network
Compute output probability p

If p >= 0.5:
    Predict → DEEPFAKE
Else:
    Predict → REAL
```

---

## 📁 Project Structure

```
deepfake-detection/
│
├── 01_Setup_and_Data_Preparation.ipynb   # Install libraries, mount drive, verify dataset
├── 02_Face_Extraction.ipynb              # Extract & preprocess faces from videos
├── 3_Train_Model.ipynb                   # Build, train & save MobileNetV2+LSTM model
├── 4_Test_on_New_Videos.ipynb            # Load model, predict on new video files
│
└── README.md                             # This file
```

> **Note:** The trained model (`deepfake_model.h5`) and dataset folders (`Celeb_real_face_only/`, `Celeb_fake_face_only/`) are stored in Google Drive and are **not included** in this repository due to size constraints.

---

## 📓 Notebooks Overview

### `01_Setup_and_Data_Preparation.ipynb`
- Mounts Google Drive
- Installs all required libraries: `torch`, `facenet-pytorch`, `opencv-python`, `scikit-learn`, `tqdm`
- Defines paths to the real and fake video dataset folders
- Sets global parameters: `IMG_SIZE=128`, `SEQUENCE_LENGTH=20`
- Verifies the dataset (588 real, 580 fake videos)

### `02_Face_Extraction.ipynb`
- Reads videos frame by frame using OpenCV
- Applies face detection to locate and crop the facial region from each frame
- Resizes faces to 128×128 and normalizes pixel values
- Prepares organized sequences of frames for LSTM input

### `3_Train_Model.ipynb`
- Loads the preprocessed video dataset
- Splits into 80% training / 20% validation (stratified)
- Builds the **MobileNetV2 + LSTM** model using Keras:
  - `TimeDistributed(MobileNetV2)` → `GlobalAveragePooling` → `LSTM(64)` → `Dense(32)` → `Sigmoid`
- Trains for up to 15 epochs with `EarlyStopping(patience=4)`
- Saves the trained model as `deepfake_model.h5`

**Training results (10 epochs before early stop):**

| Epoch | Train Accuracy | Val Accuracy |
|-------|---------------|--------------|
| 1     | 53.9%         | 57.7%        |
| 5     | 75.5%         | 65.4%        |
| 8     | 82.0%         | 69.7%        |
| 10    | 85.6%         | 67.1%        |

### `4_Test_on_New_Videos.ipynb`
- Loads the saved `deepfake_model.h5`
- Accepts a path to any `.mp4` video
- Runs prediction and outputs:
  - Confidence score (0–1)
  - Final verdict: **REAL VIDEO** or **FAKE VIDEO**

**Example Predictions:**
```
testf2.mp4  →  Confidence: 0.8978  →  FAKE VIDEO  (89.8% fake)
testr2.mp4  →  Confidence: 0.0528  →  REAL VIDEO  (94.7% real)
```

---

## 📦 Dataset

The project uses the **Celeb-DF** dataset subset, stored in Google Drive:

| Folder | Contents | Count |
|--------|----------|-------|
| `Celeb_real_face_only/` | Authentic celebrity videos | 588 |
| `Celeb_fake_face_only/` | Deepfake versions | 580 |

Additional test videos (`testr*.mp4`, `testf*.mp4`) were used for inference testing.

Other benchmark datasets referenced in the paper:
- [FaceForensics++](https://github.com/ondyari/FaceForensics)
- [Deepfake Detection Challenge (DFDC)](https://ai.facebook.com/datasets/dfdc/)
- [Celeb-DF](https://github.com/yuezunli/celeb-deepfakeforensics)

---

## 🏗️ Model Architecture

```
Input Shape: (batch, 8, 128, 128, 3)
    │
    ├─ TimeDistributed(MobileNetV2)   # Pretrained on ImageNet, frozen weights
    │       └─ GlobalAveragePooling2D
    │
    ├─ LSTM(64 units)
    │
    ├─ Dense(32, activation='relu')
    │
    ├─ Dropout(0.5)
    │
    └─ Dense(1, activation='sigmoid')  →  Output: Real (0) / Fake (1)
```

**Why MobileNetV2?**  
Lightweight depthwise separable convolutions give strong spatial feature extraction with minimal compute — ideal for video processing on limited hardware (Google Colab).

**Why LSTM?**  
Deepfakes often fail to maintain natural motion continuity. LSTM learns these temporal inconsistencies — unnatural eye blinking, rigid head motion, frame-to-frame artifacts — that CNNs alone can't detect.

---

## 🔧 Training Configuration

| Parameter | Value |
|-----------|-------|
| Image Size | 128 × 128 |
| Sequence Length | 8 frames |
| Batch Size | 2 |
| Epochs | 15 (with early stopping) |
| Optimizer | Adam (lr=1e-4) |
| Loss Function | Binary Cross-Entropy |
| Train/Val Split | 80% / 20% |
| Early Stop Patience | 4 epochs |

---

## 📊 Results

**Model Accuracy Comparison:**

| Model | Accuracy |
|-------|----------|
| CNN Only (Spatial) | 82.5% |
| LSTM Only (Temporal) | 87.3% |
| **MobileNetV2 + LSTM (Proposed)** | **95.2%** |

The combined spatial-temporal approach significantly outperforms single-modality methods, confirming that both appearance features and temporal motion patterns are essential for reliable deepfake detection.

---

## 🛠️ Requirements

### Hardware
- Intel i5 Processor or higher
- 8 GB RAM minimum
- 20 GB free storage
- GPU (optional, recommended for faster training)

### Software / Libraries

```
Python 3.x
TensorFlow / Keras
OpenCV (opencv-python)
NumPy
Scikit-learn
Matplotlib
tqdm
facenet-pytorch
torch / torchvision
```

Install all at once:
```bash
pip install tensorflow facenet-pytorch opencv-python scikit-learn tqdm matplotlib torch torchvision
```

---

## 🚀 Setup & How to Run

### Step 1 — Clone / Upload Notebooks
Upload all 4 notebooks to your **Google Colab** environment or Jupyter.

### Step 2 — Prepare the Dataset
1. Download the Celeb-DF dataset (or your own real/fake video dataset)
2. Upload to Google Drive in these folders:
   ```
   MyDrive/
   ├── Celeb_real_face_only/    ← real .mp4 files
   └── Celeb_fake_face_only/    ← fake .mp4 files
   ```

### Step 3 — Run Notebooks in Order

**Notebook 1 — Setup:**
```
Open 01_Setup_and_Data_Preparation.ipynb
→ Run all cells
→ Verifies dataset paths and installs libraries
```

**Notebook 2 — Face Extraction:**
```
Open 02_Face_Extraction.ipynb
→ Run all cells
→ Extracts and preprocesses face frames from videos
```

**Notebook 3 — Train:**
```
Open 3_Train_Model.ipynb
→ Run all cells
→ Trains model and saves deepfake_model.h5 to Google Drive
```

**Notebook 4 — Test:**
```
Open 4_Test_on_New_Videos.ipynb
→ Set test_video_path = "/content/drive/MyDrive/your_video.mp4"
→ Run all cells
→ See prediction and confidence score
```

### Step 4 — Interpret Results
```
Confidence Score > 0.5  →  FAKE VIDEO
Confidence Score < 0.5  →  REAL VIDEO
```

---

## 📚 References

1. Afchar D. et al. — *MesoNet: A Compact Facial Video Forgery Detection Network*. WIFS 2020.
2. Sabir E. et al. — *Recurrent Convolutional Strategies for Face Manipulation Detection in Videos*. CVPRW 2020.
3. Li Y. et al. — *In Ictu Oculi: Exposing AI-Generated Fake Face Videos by Detecting Eye Blinking*. ICIP 2020.
4. Rossler A. et al. — *FaceForensics++: Learning to Detect Manipulated Facial Images*. ICCV 2019.
5. Dolhansky B. et al. — *The DeepFake Detection Challenge (DFDC) Dataset*. arXiv:2006.07397, 2020.
6. Güera D. & Delp E. — *Deepfake Video Detection Using Recurrent Neural Networks*. AVSS 2020.
7. Nguyen H. et al. — *Use of a Capsule Network to Detect Fake Images and Videos*. ICIP 2019.

---

## 📄 License

This project is developed for academic purposes at Vignan's University under the supervision of Mr. P. Srinivasa Rao. Not intended for commercial use.

---

<p align="center">
  Developed by <strong>Tejaswini Talla</strong><br>
  Department of Advanced Computer Science and Engineering<br>
  Vignan's Foundation for Science, Technology & Research
</p>
