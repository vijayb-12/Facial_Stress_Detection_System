# Hybrid Facial Stress Detection System

A lightweight, dual-pipeline computer vision web app built with **Streamlit** that classifies facial expressions into three unified states — **Neutral**, **Non-Stress**, and **Stress** — by combining **MediaPipe 468-landmark geometry** with a **3-class facial expression CNN** via late probability fusion.

---

## Architecture

```text
Input Image (Upload / Camera)
        │
        ▼
MediaPipe 468-Landmark Detector (FaceLandmarker / FaceMesh)
   ├──► Geometry Branch:
   │      468 (x, y) landmarks → centroid-centered & RMS-radius normalized (936 features)
   │      → StandardScaler → RandomForestClassifier (200 trees, balanced)
   │      → p_landmark = [neutral, non_stress, stress]
   │
   └──► Appearance Branch:
          Padded face crop (~10%) → grayscale (optional CLAHE if dim) → 48×48×1 in [0, 1]
          → Pre-trained 3-class CNN (cnn_stress_3class.h5)
          → p_cnn = [neutral, non_stress, stress]
                                │
                                ▼
             Late Fusion: p_hybrid = w_landmark · p_landmark + w_cnn · p_cnn
                          (default weights: 0.40 Landmark RF / 0.60 CNN)
```

### Key Improvements Over the Legacy Codebase
- **No scaling bug at inference:** `StandardScaler` is embedded inside a scikit-learn `Pipeline` saved with `joblib`, eliminating the legacy `scaler.fit_transform([single_sample])` bug.
- **Position & scale invariance:** Raw pixel coordinates in `datan.csv` vary substantially by class in centroid and bounding-box width (e.g. `stress` mean `cx=407, w=198` vs `neutral` mean `cx=297, w=130`). `src/config.py::normalize_landmarks` centers each face on its centroid and scales isotropically by RMS radius so the classifier focuses on facial geometry rather than screen location or image resolution.
- **Smooth real-time & video pipeline:** Uses direct CNN forward-pass inference (`training=False`), `SmoothStressTracker` (configurable frame skipping + rolling probability smoothing), and `streamlit-webrtc` with `async_processing=True` for lag-free live webcam monitoring and downloadable annotated video analysis.
- **2-Tab UI:**
  - **Image (Upload / Capture):** Single-photo upload or camera snapshot, optional MediaPipe mesh overlay, `48×48` grayscale CNN preview, probability charts, and model metrics.
  - **Real-Time Live / Video:** Live WebRTC webcam monitoring (click **START**) and `.mp4`/`.mov`/`.avi` upload with live preview, stress distribution chart, stress-over-time timeline, and annotated `.mp4` download.
- **MediaPipe 1.x & 0.10.x compatibility:** `src/landmark_extractor.py` supports both the modern Tasks API (`FaceLandmarker` using `models/face_landmarker.task`) and legacy `mp.solutions.face_mesh`.
- **Cloud-ready packaging:** Uses `opencv-python-headless`, `tensorflow-cpu`, `packages.txt`, and `.streamlit/config.toml` for smooth deployment on Streamlit Community Cloud.

---

## Repository Structure

```text
Facial_Stress_Detection_System/
├── app.py                         # Main Streamlit web app (Upload / Camera / Mode Toggle / Charts)
├── models/
│   ├── cnn_stress_3class.h5       # Pre-trained 3-class CNN (48x48x1 grayscale)
│   ├── face_landmarker.task       # MediaPipe FaceLandmarker model bundle
│   ├── landmark_rf.pkl            # Trained Pipeline (StandardScaler + RandomForest)
│   └── model_metrics.json         # Evaluation metrics from hold-out split
├── src/
│   ├── __init__.py
│   ├── config.py                  # Class labels, paths, weights, and landmark normalization
│   ├── train_landmarks.py         # Reproducible Landmark RF training script
│   ├── landmark_extractor.py      # MediaPipe 468-point extraction + mesh overlay + face crop
│   └── predictor.py               # Hybrid late-fusion predictor
├── .streamlit/
│   └── config.toml                # Dark theme & headless server configuration
├── packages.txt                   # Linux system libraries for OpenCV on cloud hosts
├── requirements.txt               # Minimal pinned Python dependencies
├── .gitignore                     # Excludes venv, caches, raw CSVs, zips, videos
└── README.md
```

---

## Landmark RandomForest Evaluation

Trained on `datan.csv` (**14,265** valid samples, `0` dropped rows; **80/20 stratified split**, `random_state=42`):

| Metric | Value |
| :--- | :---: |
| **Accuracy** | `99.23%` |
| **Macro F1** | `99.24%` |
| **Model Size** | `2.90 MB` |

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `neutral` | 0.9946 | 0.9913 | 0.9929 | 921 |
| `non_stress` | 0.9930 | 0.9942 | 0.9936 | 858 |
| `stress` | 0.9898 | 0.9916 | 0.9907 | 1,074 |

**Confusion Matrix** (`[neutral, non_stress, stress]`):

| True \ Predicted | Neutral | Non-Stress | Stress |
| :--- | :---: | :---: | :---: |
| **Neutral** | 913 | 1 | 7 |
| **Non-Stress** | 1 | 853 | 4 |
| **Stress** | 4 | 5 | 1,065 |

> *Note:* Because `datan.csv` contains sequential video frames, random stratified split accuracy reflects within-dataset performance and can be optimistic on unseen subjects.

---

## Local Setup & Usage

1. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **(Optional) Retrain the Landmark RandomForest model**
   ```powershell
   python src/train_landmarks.py --csv "path\to\datan.csv"
   ```

3. **Run the Streamlit app**
   ```powershell
   streamlit run app.py
   ```

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (`.gitignore` excludes raw datasets, videos, zips, and virtual environments).
2. Open [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select the repository, branch `main`, and main file path `app.py`.
4. Click **Deploy**.

> **Privacy Note:** Uploaded images and camera snapshots are processed strictly in memory and are never saved to disk.
