# TrafficVision AI
### Smart Traffic Monitoring with YOLO11n

TrafficVision AI is a computer-vision prototype for detecting and classifying vehicles in traffic-camera images. It uses a fine-tuned **YOLO11n** object-detection model and provides a browser-based interface powered by **ONNX Runtime Web**.

The project was developed as a proof of concept using a public vehicle-detection dataset. The model was trained and evaluated in Google Colab; the exported ONNX model is used by the web application for in-browser inference.

> **Project status:** Proof of concept. The reported metrics come from the held-out static-image test set and should not be interpreted as a guarantee of performance on every live camera, location, weather, or lighting condition.

---

## Preview

The repository includes training and evaluation visualizations generated during the experiment.

### Training results
![YOLO training results](public/images/training/results.png)

### Confusion matrix
![Confusion matrix](public/images/training/confusion_matrix.png)

### Precision-recall curve
![Precision-recall curve](public/images/training/BoxPR_curve.png)

### Example validation predictions
![Validation predictions](public/images/training/val_batch0_pred.jpg)

Additional training visualizations are available in [`public/images/training/`](public/images/training/).

---

## Key features

- Detects vehicles in uploaded traffic images and camera frames.
- Classifies detected objects into eight vehicle categories.
- Displays bounding boxes, predicted classes, and confidence scores.
- Runs model inference in the browser using ONNX Runtime Web.
- Includes model training, evaluation, inference, and ONNX-export documentation in a Jupyter/Google Colab notebook.

## Vehicle categories

The model uses the following eight classes:

| Class ID | Category |
|---:|---|
| 0 | auto |
| 1 | bus |
| 2 | car |
| 3 | lcv |
| 4 | motorcycle |
| 5 | multiaxle |
| 6 | tractor |
| 7 | truck |

## Dataset

**Vehicle Detection 8 Classes**  
Source: [Kaggle – Vehicle Detection 8 Classes](https://www.kaggle.com/datasets/sakshamjn/vehicle-detection-8-classes-object-detection)

The prepared dataset contains **8,209 images** and **26,053 bounding-box annotations** across the eight classes. The final split used a fixed random seed (42):

| Split | Images |
|---|---:|
| Training | 5,746 |
| Validation | 1,621 |
| Test | 842 |
| **Total** | **8,209** |

The dataset was checked for duplicate files, missing/orphan labels, empty annotations, and bounding-box boundary anomalies. Eighteen images with empty label files were retained as negative samples.

Please review and comply with the dataset provider's license and attribution terms before redistributing any dataset content. The dataset itself is not included in this repository.

## Model and experiment

- **Architecture:** YOLO11n
- **Framework:** Ultralytics / PyTorch
- **Training environment:** Google Colab with NVIDIA T4 GPU
- **Training duration:** 30 epochs
- **Image size:** 640 × 640
- **Batch size:** 16
- **Random seed:** 42
- **Deployment format:** ONNX
- **ONNX input:** `[1, 3, 640, 640]`
- **ONNX output:** `[1, 12, 8400]` (4 box values + 8 class scores)

### Held-out test results

Evaluation was performed on 842 test images containing 2,530 ground-truth instances.

| Metric | Result |
|---|---:|
| Precision | 77.59% |
| Recall | 78.42% |
| mAP@50 | 83.95% |
| mAP@50–95 | 59.66% |

Inference speed measured on the Colab T4 environment was approximately 4.9 ms per image for the model inference stage. Actual performance varies with hardware, browser, and input conditions.

---

## Repository structure

```text
.
├── docs/                       # Static project presentation (GitHub Pages)
├── ml/
│   ├── configs/                # Dataset configuration
│   ├── notebooks/              # Training / experiment notebooks
│   └── scripts/                # ONNX export and inspection utilities
├── public/
│   ├── images/
│   │   └── training/           # Training plots and prediction examples
│   └── models/
│       └── best.onnx           # Exported model used by the web app
├── reports/
│   ├── evaluation/             # Evaluation artifacts
│   └── inference/              # Inference outputs and CSV summaries
├── src/
│   ├── app/                    # Next.js routes and UI
│   ├── components/             # UI components
│   ├── hooks/                  # Browser camera hook
│   ├── lib/model/              # ONNX loading, preprocessing and postprocessing
│   └── types/                  # TypeScript types
├── requirements.txt            # Python / ML dependencies
├── package.json                # Node.js dependencies and scripts
└── README.md
```

## Installation and running locally

The project has two environments:

1. **Web application:** Next.js, React, TypeScript, and ONNX Runtime Web.
2. **ML workflow:** Python dependencies for dataset preparation, training, evaluation, and ONNX export.

### 1. Run the web application

Requirements:
- Node.js 22 or later
- npm

Install dependencies and start the development server:

```bash
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

For a production build:

```bash
npm run build
npm run start
```

The web application loads the ONNX model from `public/models/best.onnx`. Make sure the model file is present at that exact path.

### 2. Set up the Python environment

Python 3.10–3.12 is recommended for broad compatibility with the ML dependencies. Create and activate a virtual environment:

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the Python dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with the CUDA version and GPU available on your machine. Google Colab's preconfigured runtime was used for the reported experiment.

### 3. Run the experiment notebook

Open `TrafficVision_AI.ipynb` (or the notebook stored under `ml/notebooks/`) in Google Colab or Jupyter.

The notebook documents the workflow:
1. Load and validate the prepared dataset.
2. Inspect and correct annotation issues.
3. Create train/validation/test splits.
4. Fine-tune YOLO11n.
5. Evaluate the model on the held-out test split.
6. Run inference on unseen test images.
7. Export and inspect the ONNX model.

**Dataset note:** The notebook was originally prepared for Google Colab and uses `/content/...` paths in some cells. To run it locally, update those paths to your local dataset and output directories, and ensure the dataset follows the expected YOLO directory structure. The notebook's saved outputs document the completed experiment; rerunning training is not required just to inspect the results.

### 4. Export the ONNX model (optional)

If you need to regenerate the ONNX file from the trained checkpoint, place `best.pt` at the repository root and run:

```bash
python ml/scripts/export-onnx.py
python ml/scripts/inspect-onnx.py
```

The exported model is expected at:

```text
public/models/best.onnx
```

This step is optional when the repository already contains the trained `best.onnx` model.

---

## Source code and artifacts

- **Experiment notebook:** `TrafficVision_AI.ipynb`
- **Python dependencies:** `requirements.txt`
- **Web application dependencies:** `package.json`
- **Exported model:** `public/models/best.onnx`
- **Training visualizations:** `public/images/training/`
- **Evaluation and inference artifacts:** `reports/`

Do not commit the full dataset, private credentials, or large temporary training files unless explicitly required. Check repository file-size limits before uploading model binaries.

## Limitations

- The model was trained on one public dataset; its class distribution and camera perspectives may not represent all traffic environments.
- Static-image test performance does not establish real-time video performance in every deployment scenario.
- Small or partially occluded vehicles may be harder to detect.
- The 10-image qualitative inference sample is illustrative; quantitative conclusions should be based on the full held-out test evaluation.

## Acknowledgements

- Dataset: [Saksham Jain – Vehicle Detection 8 Classes](https://www.kaggle.com/datasets/sakshamjn/vehicle-detection-8-classes-object-detection)
- Detection framework: [Ultralytics](https://github.com/ultralytics/ultralytics)
- Browser inference: [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html)
