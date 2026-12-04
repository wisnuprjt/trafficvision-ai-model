# TrafficVision AI

### Smart Traffic Monitoring · Computer Vision · YOLO11n

TrafficVision AI is a computer-vision proof of concept that detects and classifies vehicles in traffic-camera images. It uses a custom-trained YOLO11n object-detection model with eight vehicle categories. The trained model is also exported to ONNX and integrated into a browser-based demo powered by ONNX Runtime Web.

## Project links

| Resource | Link |
|---|---|
| **Live Demo** | [https://trafficvisionai.vercel.app/](https://trafficvisionai.vercel.app/) |
| **GitHub Pages** | [https://wisnuprjt.github.io/trafficvision-ai-model/](https://wisnuprjt.github.io/trafficvision-ai-model/) |
| **Model Repository** | [https://github.com/wisnuprjt/trafficvision-ai-model](https://github.com/wisnuprjt/trafficvision-ai-model) |

> **Project scope:** This is a proof of concept for static traffic-image vehicle detection. The browser demo can also analyze sampled camera frames, but the reported model metrics below are from the held-out static-image test split. They should not be interpreted as a guarantee of performance in every real-world traffic environment.

---

## 1. Problem and objective

The project explores how computer vision can support a Smart City traffic-monitoring dashboard. Given a traffic-camera image, the model predicts vehicle locations with bounding boxes and assigns each detected vehicle to one of eight categories.

The main objectives are to:

- Build an object-detection pipeline using a pretrained YOLO model.
- Prepare and split an open-source vehicle-detection dataset.
- Fine-tune and evaluate the model using Python and PyTorch-based tooling.
- Run inference on sample traffic images and save visual prediction outputs.
- Export the trained model to ONNX for browser-based inference.

## 2. Dataset and preparation

**Dataset:** [Vehicle Detection 8 Classes — Kaggle](https://www.kaggle.com/datasets/sakshamjn/vehicle-detection-8-classes-object-detection)

The prepared dataset contains **8,209 images** and **26,053 bounding-box annotations** across eight vehicle classes.

| Split | Images |
|---|---:|
| Training | 5,746 |
| Validation | 1,621 |
| Test | 842 |
| **Total** | **8,209** |

The split was generated using random seed `42`. Dataset preparation included checks for duplicate images, label consistency, empty annotations, and bounding-box boundary anomalies. Eighteen images with empty label files were retained as negative samples.

### Vehicle classes

| Class ID | Category |
|---:|---|
| 0 | Auto |
| 1 | Bus |
| 2 | Car |
| 3 | LCV |
| 4 | Motorcycle |
| 5 | Multiaxle |
| 6 | Tractor |
| 7 | Truck |

The dataset itself is not included in this repository. Please follow the dataset provider's license and attribution terms when using or redistributing dataset content.

## 3. Model and implementation

| Item | Configuration |
|---|---|
| Model | YOLO11n (pretrained, fine-tuned) |
| Framework | Ultralytics / PyTorch |
| Training environment | Google Colab, NVIDIA T4 GPU |
| Epochs | 30 |
| Input resolution | 640 × 640 |
| Batch size | 16 |
| Random seed | 42 |
| Export format | ONNX |
| ONNX input shape | `[1, 3, 640, 640]` |
| ONNX output shape | `[1, 12, 8400]` |

The training and experiment workflow is documented in [`TrafficVision_AI.ipynb`](TrafficVision_AI.ipynb). The notebook covers dataset preparation, model training, evaluation, inference, and ONNX export/inspection. Its saved outputs document the completed experiment; rerunning the full training process is not necessary just to review the reported results.

### Training artifacts

The repository includes selected plots and evaluation visualizations from the experiment. The previews below are intentionally displayed as compact thumbnails; select an image to open the full-size artifact.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="public/images/training/results.png">
        <img src="public/images/training/results.png" width="320" alt="YOLO11n training results overview">
      </a><br>
      <strong>Training results</strong><br>
      <sub><a href="public/images/training/results.png">Open full-size image</a></sub>
    </td>
    <td align="center" width="50%">
      <a href="public/images/training/confusion_matrix.png">
        <img src="public/images/training/confusion_matrix.png" width="320" alt="YOLO11n confusion matrix">
      </a><br>
      <strong>Confusion matrix</strong><br>
      <sub><a href="public/images/training/confusion_matrix.png">Open full-size image</a></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="public/images/training/BoxPR_curve.png">
        <img src="public/images/training/BoxPR_curve.png" width="320" alt="Precision-recall curve">
      </a><br>
      <strong>Precision–recall curve</strong><br>
      <sub><a href="public/images/training/BoxPR_curve.png">Open full-size image</a></sub>
    </td>
    <td align="center" width="50%">
      <a href="public/images/training/BoxP_curve.png">
        <img src="public/images/training/BoxP_curve.png" width="320" alt="Precision curve">
      </a><br>
      <strong>Precision curve</strong><br>
      <sub><a href="public/images/training/BoxP_curve.png">Open full-size image</a></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="public/images/training/BoxR_curve.png">
        <img src="public/images/training/BoxR_curve.png" width="320" alt="Recall curve">
      </a><br>
      <strong>Recall curve</strong><br>
      <sub><a href="public/images/training/BoxR_curve.png">Open full-size image</a></sub>
    </td>
    <td align="center" width="50%">
      <a href="public/images/training/BoxF1_curve.png">
        <img src="public/images/training/BoxF1_curve.png" width="320" alt="F1 curve">
      </a><br>
      <strong>F1 curve</strong><br>
      <sub><a href="public/images/training/BoxF1_curve.png">Open full-size image</a></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="public/images/training/val_batch0_pred.jpg">
        <img src="public/images/training/val_batch0_pred.jpg" width="320" alt="Validation batch prediction example">
      </a><br>
      <strong>Validation prediction example</strong><br>
      <sub><a href="public/images/training/val_batch0_pred.jpg">Open full-size image</a></sub>
    </td>
    <td align="center" width="50%">
      <sub>Selected training and evaluation artifacts from the YOLO11n experiment.</sub>
    </td>
  </tr>
</table>

## 4. Evaluation

The final evaluation was performed on the held-out test split of **842 images containing 2,530 ground-truth instances**.

| Metric | Result |
|---|---:|
| Precision | **77.59%** |
| Recall | **78.42%** |
| mAP@50 | **83.95%** |
| mAP@50–95 | **59.66%** |

### Class-wise mAP@50

| Vehicle class | mAP@50 |
|---|---:|
| Auto | 87.6% |
| Bus | 86.3% |
| Car | 93.9% |
| LCV | 66.2% |
| Motorcycle | 87.5% |
| Multiaxle | 76.5% |
| Tractor | 95.8%* |
| Truck | 77.9% |

*The tractor result is based on a comparatively small number of test instances (18), so it should be interpreted cautiously.*

The recorded inference time during evaluation on the Colab T4 environment was approximately **4.9 ms per image for the model inference stage**. This is a GPU experiment measurement, not the browser inference time. Browser inference time depends on the user's device and browser and is measured in the Live Demo.

## 5. Inference examples

The repository's [`assets/inference/`](assets/inference/) directory contains **10 saved prediction visualizations**. Each image displays the model's predicted bounding boxes, vehicle labels, and confidence scores.

These images are qualitative examples generated from the original `dataset_clean` image collection. They are provided to demonstrate the inference output; they are **not claimed as a separate 10-image held-out test benchmark**. Quantitative performance is reported using the full 842-image held-out test split above. The project presentation page also displays the 10 visual examples.

## 6. Run locally

### Requirements

- Python 3.10–3.12 recommended
- pip
- The trained checkpoint [`best.pt`](best.pt)
- A traffic image for inference

### Install dependencies

Create and activate a virtual environment:

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with your local CUDA and GPU environment. The reported experiment was run in Google Colab using its preconfigured environment.

### Run inference with the trained checkpoint

After installing the dependencies, run the following Python code from the repository root. Replace `path/to/traffic-image.jpg` with the path to your own image.

```python
from ultralytics import YOLO

# Load the trained YOLO11n checkpoint
model = YOLO("best.pt")

# Run vehicle detection on a traffic image
results = model.predict(
    source="path/to/traffic-image.jpg",
    imgsz=640,
    conf=0.25,
    save=True,
)

# Print detected classes and confidence scores
for result in results:
    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]
        print(f"{class_name}: {confidence:.3f}")
```

Ultralytics saves the annotated prediction image under its `runs/detect/predict/` output directory by default.

### Review the experiment notebook

Open [`TrafficVision_AI.ipynb`](TrafficVision_AI.ipynb) in [Google Colab](https://colab.research.google.com/) or Jupyter Notebook. The notebook was developed for a Colab environment and uses `/content/...` paths in some cells. To rerun it locally, update those paths and provide the dataset in the expected YOLO directory structure.

## 7. Browser demo architecture

The Live Demo uses the exported ONNX model with **ONNX Runtime Web**. Image preprocessing, model inference, and postprocessing run in the browser. The application does not send the input image to an inference API or upload it to a backend for model inference.

The web application is maintained separately from this model repository:

- Live application: [trafficvisionai.vercel.app](https://trafficvisionai.vercel.app/)
- Web application source: [github.com/wisnuprjt/trafficvisionai](https://github.com/wisnuprjt/trafficvisionai)

## 8. Repository structure

```text
trafficvision-ai-model/
├── assets/
│   └── inference/              # 10 saved inference visualizations
├── public/
│   └── images/
│       └── training/           # Training plots and evaluation artifacts
├── README.md
├── index.html                  # GitHub Pages project presentation
├── TrafficVision_AI.ipynb      # Python training and experiment notebook
├── best.pt                     # Trained YOLO11n checkpoint
└── requirements.txt            # Python / ML dependencies
```

The GitHub Pages presentation is published from the root `index.html`; its inference gallery uses the images in `assets/inference/`.

## 9. Limitations

- The dataset is a public benchmark-style collection and may not represent every traffic camera, region, weather condition, or lighting environment.
- Detection quality can decrease for small, distant, blurred, or occluded vehicles.
- The reported metrics describe the held-out static-image test split; they do not establish performance across all live-camera conditions.
- Browser inference speed varies by device, browser, and available hardware acceleration.
- The inference gallery is qualitative and should not be interpreted as an additional quantitative test set.

## Acknowledgements

- Dataset: [Saksham Jain — Vehicle Detection 8 Classes](https://www.kaggle.com/datasets/sakshamjn/vehicle-detection-8-classes-object-detection)
- Model framework: [Ultralytics](https://github.com/ultralytics/ultralytics)
- Browser inference runtime: [ONNX Runtime Web](https://onnxruntime.ai/docs/get-started/with-javascript/web.html)

---

**Created by Wisnu Parijata.**
