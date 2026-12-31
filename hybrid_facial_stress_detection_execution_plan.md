# Hybrid Facial Stress Detection System (MediaPipe 468-Landmark + CNN)
## Full Execution & Deployment Plan (Local Setup → Streamlit Community Cloud)

---

### Project Overview
- **New Workspace Folder (Target):** `Facial_Stress_Detection_System/` (open in Antigravity IDE)
- **Reference Folder (Source, Read-Only):** `C:\Users\vijay\Project_25\CV_platform\CV_platform\Emotion-Detection-V1`
- **Goal:** Unify the two existing approaches into one clean, lightweight, bug-free **Hybrid Facial Stress Detection** repository and deploy it for free on **Streamlit Community Cloud**.
- **Target Classes (Unified 3-Class Schema):** `neutral`, `non_stress`, `stress`

> **Important Rule for the Agent:** Do **NOT** modify, delete, or move any files inside the reference folder (`Emotion-Detection-V1`). Only **copy** the exact required model weights and CSV file into the new `Facial_Stress_Detection_System/` workspace, and reference the legacy Python scripts only for logic/schema alignment.

---

## 1. Target Repository Structure

Create the following clean structure inside `Facial_Stress_Detection_System/` (total repo size should stay around **30–40 MB**, excluding datasets, zips, and videos):

```text
Facial_Stress_Detection_System/
├── app.py                         # Main Streamlit web app (Upload / Camera / Mode Toggle / Charts)
├── models/
│   ├── cnn_stress_3class.h5       # Copied from Emotion-Detection-V1 (newfinal21_model_vgood.h5)
│   ├── landmark_rf.pkl            # Freshly trained Pipeline (StandardScaler + RandomForest) from datan.csv
│   └── model_metrics.json         # Saved evaluation metrics (accuracy, macro F1, confusion matrix)
├── src/
│   ├── __init__.py
│   ├── config.py                  # Unified class labels, paths, default fusion weights
│   ├── train_landmarks.py         # Clean training script referencing datan.csv
│   ├── landmark_extractor.py      # MediaPipe 468-point extraction + face crop helper
│   └── predictor.py               # Hybrid late-fusion predictor (Landmark ML + CNN)
├── .streamlit/
│   └── config.toml                # Clean theme & headless server settings
├── requirements.txt               # Minimal, pinned dependencies for Streamlit Community Cloud
├── packages.txt                   # System libs for OpenCV on Linux (libgl1, libglib2.0-0)
├── .gitignore                     # Excludes venv, caches, raw datasets, zips, mp4s
└── README.md                      # Project overview, architecture, metrics, and live demo link
```

---

## 2. Phase-by-Phase Execution Plan

### Phase 1: Copy Required Assets & Reference Audit
Copy **only** these exact assets from `C:\Users\vijay\Project_25\CV_platform\CV_platform\Emotion-Detection-V1` into `Facial_Stress_Detection_System/`:

| Source File (in `Emotion-Detection-V1`) | Destination (in `Facial_Stress_Detection_System`) | Purpose |
| :--- | :--- | :--- |
| `Facial Emotion- KNOWLEDGE DOCTOR/faceexp_newds/newfinal21_model_vgood.h5` | `models/cnn_stress_3class.h5` | Best pre-trained 3-class CNN (`48×48×1` grayscale) |
| `csv_files/datan.csv` | *(Read directly during training, do NOT commit to Git)* | 14,265 rows of 468-point landmarks (`Class`, `x1..y468`) |

**Optional check:** Also inspect `Facial Emotion- KNOWLEDGE DOCTOR/test.py` and `Test_RF.py` / `Training_RF.py` in the reference folder to confirm:
- Exact class index order expected by `newfinal21_model_vgood.h5` (expected: `['neutral', 'non_stress', 'stress']`).
- Exact pixel normalization used during CNN inference (expected: grayscale `48×48` divided by `255.0`).
- Exact landmark coordinate format in `datan.csv` (937 columns: `Class`, `x1`, `y1`, ..., `x468`, `y468`).

---

### Phase 2: Create Configuration & Git Hygiene

1. **Create `.gitignore`** to keep the repo lightweight and clean:
   ```gitignore
   __pycache__/
   *.pyc
   .env
   venv/
   .venv/
   data/
   *.csv
   *.zip
   *.mp4
   *.docx
   .DS_Store
   ```
2. **Create `src/config.py`**:
   - Define `PROJECT_ROOT = Path(__file__).resolve().parent.parent`
   - Define `MODELS_DIR = PROJECT_ROOT / "models"`
   - Define `CNN_MODEL_PATH = MODELS_DIR / "cnn_stress_3class.h5"`
   - Define `LANDMARK_MODEL_PATH = MODELS_DIR / "landmark_rf.pkl"`
   - Define `METRICS_PATH = MODELS_DIR / "model_metrics.json"`
   - Define `CLASS_LABELS = ["neutral", "non_stress", "stress"]`
   - Define `DEFAULT_LANDMARK_WEIGHT = 0.4` and `DEFAULT_CNN_WEIGHT = 0.6`
   - Define `CNN_INPUT_SIZE = (48, 48)`

---

### Phase 3: Retrain the Missing Landmark Model (`src/train_landmarks.py`)

In the legacy repo, `Test_RF.py` had a critical bug (`scaler.fit_transform([face_data])` on a single sample), and no `.pkl` files were saved. Fix both cleanly:

1. Load `C:\Users\vijay\Project_25\CV_platform\CV_platform\Emotion-Detection-V1\csv_files\datan.csv` (accept `--csv` CLI arg so it's reusable).
2. Drop any rows with `NaN` values and validate that labels match `CLASS_LABELS`.
3. Split into stratified `80% train / 20% test` (`random_state=42`).
4. Build a single scikit-learn `Pipeline`:
   - `("scaler", StandardScaler())`
   - `("clf", RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1, class_weight="balanced"))`
5. Fit on `X_train, y_train`.
6. Evaluate on `X_test, y_test`:
   - Print Accuracy, Macro F1-score, Classification Report, and Confusion Matrix.
   - Save metrics + class order to `models/model_metrics.json`.
7. Save the **entire Pipeline** using `joblib.dump(pipeline, LANDMARK_MODEL_PATH)` (or `pickle.dump`—`joblib` is smaller and faster for Random Forests).
   - Because `StandardScaler` is **inside** the Pipeline, inference only needs `pipeline.predict_proba([features])` — **never** call `fit_transform` at inference time!

---

### Phase 4: Build Landmark Extractor & Hybrid Predictor

#### A. `src/landmark_extractor.py`
Use `mediapipe` Face Mesh directly (avoiding `cvzone` if possible so dependencies stay leaner and more stable on Linux cloud hosts):
- Input: RGB or BGR image (`numpy.ndarray`).
- Configure `mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=False, min_detection_confidence=0.5)`.
- Extract:
  1. **468 `(x, y)` landmark coordinates** flattened into a 936-length float vector (matching the exact scale/format of `datan.csv` — verify whether `datan.csv` stores pixel coordinates or normalized `[0, 1]` coordinates before finalizing!).
  2. **Face bounding box** `(x1, y1, x2, y2)` derived from landmark min/max with ~10% padding (clamped to image bounds) for cropping the face for the CNN.
  3. **Annotated image** with a clean, subtle MediaPipe tessellation/contour mesh overlay for display in Streamlit.
- Handle edge cases gracefully: if no face is detected, return `None` with a clear message (`"No face detected. Try a clearer, front-facing photo."`).

#### B. `src/predictor.py`
Build a `HybridStressPredictor` class:
1. **Lazy / cached loading** of `cnn_stress_3class.h5` (using `tf.keras.models.load_model(..., compile=False)` to save memory and speed up startup) and `landmark_rf.pkl`.
2. **`predict_landmarks(features)`:** Calls `landmark_pipeline.predict_proba([features])[0]` and aligns probabilities to `CLASS_LABELS`.
3. **`predict_cnn(face_crop_bgr)`:**
   - Converts to grayscale, applies optional light CLAHE contrast enhancement if dim, resizes to `48×48`, scales to `[0, 1]`, reshapes to `(1, 48, 48, 1)`.
   - Runs `cnn_model.predict(tensor, verbose=0)[0]` and aligns probabilities to `CLASS_LABELS`.
4. **`predict_hybrid(image_bgr, w_landmark=0.4, w_cnn=0.6)`:**
   - Extracts landmarks + face crop via `landmark_extractor.py`.
   - Computes both probability vectors.
   - Late fusion: `p_hybrid = (w_landmark * p_landmark) + (w_cnn * p_cnn)` (normalized so weights sum to 1).
   - Returns a structured dict with:
     - `label`, `confidence`
     - `probs_landmark`, `probs_cnn`, `probs_hybrid`
     - `annotated_image` (with MediaPipe mesh)
     - `face_crop` (48×48 preview or zoomed crop)
     - `latency_ms`

---

### Phase 5: Build the Streamlit Web App (`app.py`)

Design a clean, recruiter-friendly UI:

1. **Page config:** `st.set_page_config(page_title="Hybrid Facial Stress Detector", page_icon="🧠", layout="wide")`.
2. **Model caching:** Wrap `HybridStressPredictor()` initialization in `@st.cache_resource` so models load **once** and stay within Streamlit Community Cloud's free RAM limits.
3. **Sidebar Controls:**
   - **Mode selector:** `Hybrid Ensemble (Recommended)` | `MediaPipe Landmarks Only` | `CNN Only`
   - **Fusion weight slider (shown in Hybrid mode):** Adjust `CNN Weight` vs `Landmark Weight` (default `0.6 / 0.4`).
   - **Display toggles:** Show Face Mesh Overlay, Show Cropped Face Input.
   - **Short Privacy Note:** *"Images are processed in memory and never stored."*
4. **Main Area:**
   - **Input Tabs:** `Upload Image` (`jpg`, `jpeg`, `png`) and `Camera Snapshot` (`st.camera_input`).
   - **Results (2 columns):**
     - Left: Annotated image with MediaPipe mesh + face crop preview.
     - Right: Predicted class badge (`Stress` / `Neutral` / `Non-Stress`), confidence %, inference latency (`ms`), and a clean probability bar chart comparing **Landmark vs. CNN vs. Hybrid**.
   - **Expandable "Model Performance & Architecture" section:** Displays metrics loaded from `models/model_metrics.json` and a brief explanation of how both pipelines work together.

---

### Phase 6: Environment Files for Cloud Deployment

1. **`requirements.txt`** (keep minimal so Streamlit builds fast):
   ```text
   streamlit>=1.38.0
   opencv-python-headless>=4.9.0
   mediapipe>=0.10.14
   tensorflow-cpu>=2.16.0
   scikit-learn>=1.4.0
   joblib>=1.3.0
   numpy>=1.26.0
   pillow>=10.0.0
   ```
   *(Using `opencv-python-headless` and `tensorflow-cpu` is critical on Linux cloud hosts to avoid GUI library errors and keep RAM usage low.)*

2. **`packages.txt`** (for Streamlit Community Cloud system packages):
   ```text
   libgl1
   libglib2.0-0
   ```

3. **`.streamlit/config.toml`**:
   ```toml
   [server]
   headless = true
   maxUploadSize = 10

   [theme]
   base = "dark"
   primaryColor = "#4F46E5"
   ```

---

### Phase 7: Local Verification Checklist

Before pushing to GitHub, run locally in `Facial_Stress_Detection_System/`:
1. `pip install -r requirements.txt`
2. `python src/train_landmarks.py --csv "C:\Users\vijay\Project_25\CV_platform\CV_platform\Emotion-Detection-V1\csv_files\datan.csv"`
   - Confirm `models/landmark_rf.pkl` and `models/model_metrics.json` are generated.
3. `streamlit run app.py`
   - Test with an uploaded front-facing photo.
   - Test with a camera snapshot.
   - Verify all 3 modes (`Hybrid`, `Landmarks`, `CNN`) return predictions without errors.
   - Verify an image with **no face** shows a friendly warning instead of crashing.

---

### Phase 8: Push to GitHub & Deploy Free on Streamlit Community Cloud

1. **Initialize Git & Push:**
   ```bash
   git init
   git add .
   git status   # Confirm NO csv, zip, mp4, or venv files are staged!
   git commit -m "Initial commit: Hybrid Facial Stress Detection System"
   git branch -M main
   git remote add origin https://github.com/<YOUR_USERNAME>/facial-stress-detection.git
   git push -u origin main
   ```
2. **Deploy on Streamlit Community Cloud:**
   - Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
   - Click **New app**.
   - Select your repo: `<YOUR_USERNAME>/facial-stress-detection`.
   - Branch: `main` | Main file path: `app.py`.
   - Click **Deploy**.
   - Wait 2–4 minutes for packages to install. Once live, copy your `https://<app-name>.streamlit.app` URL and add it to your `README.md` and resume!

---

### Ready-to-Paste Prompt for Your Antigravity Coding Agent

Paste the prompt below into your agent inside `Facial_Stress_Detection_System/`:

```text
Follow EXECUTION_PLAN.md in this workspace to build the complete Hybrid Facial Stress Detection System.
Use C:\Users\vijay\Project_25\CV_platform\CV_platform\Emotion-Detection-V1 strictly as a read-only reference folder (do not modify or delete anything there).

Start with Phase 1 to Phase 6:
1. Copy newfinal21_model_vgood.h5 to models/cnn_stress_3class.h5.
2. Check the exact coordinate format (pixel vs normalized) of csv_files/datan.csv and class order of the legacy scripts so landmark_extractor.py matches training data exactly.
3. Create src/config.py, src/train_landmarks.py, src/landmark_extractor.py, src/predictor.py, app.py, requirements.txt, packages.txt, .streamlit/config.toml, .gitignore, and README.md.
4. Run src/train_landmarks.py on datan.csv to generate models/landmark_rf.pkl and models/model_metrics.json.
5. Verify everything imports cleanly and give me the exact command to test the Streamlit app locally.
```