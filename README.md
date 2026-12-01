# 🌿 Plant Leaf Health Classification

An end-to-end machine learning project comparing traditional
machine learning and deep learning for tomato leaf health
classification.

The system classifies tomato leaf images into two categories:
**Healthy** and **Diseased**.

## 🔗 Project Links

| Platform | Link |
|---|---|
| GitHub | [Source Code](https://github.com/gowtha369/Thesis_codes) |
| Hugging Face | [Trained Models](https://huggingface.co/godu24/plant-leaf-health-classifier) |
| Streamlit | [Live Application](https://plant-leaf-health-classifier.streamlit.app) |

## 🚀 Project Overview

This project compares Support Vector Machine (SVM) and
MobileNetV3Small using a shared dataset and evaluation procedure.

The trained models are hosted on Hugging Face and integrated
into an interactive Streamlit application that supports
real-time image classification.

The current implementation is a reconstructed experiment
based on the original thesis project using a replacement dataset.

## 📊 Dataset

- Source: [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage)
- Crop: Tomato
- Classification: Binary
- Random seed: 42
- Total images after cleaning: 17,592

| Dataset Split | Healthy | Diseased | Total |
|---|---:|---:|---:|
| Training | 1,009 | 10,146 | 11,155 |
| Validation | 252 | 2,546 | 2,798 |
| Testing | 330 | 3,309 | 3,639 |
| **Total** | **1,591** | **16,001** | **17,592** |

### Data Preparation

- Selected tomato leaf images from PlantVillage.
- Converted disease categories into binary labels.
- Preserved the official test split.
- Removed 568 training images associated with known
  overlapping leaf groups.
- Used stratified group-aware validation splitting.
- Applied class weighting to address class imbalance.
- Verified that known leaf groups do not overlap across splits.

Some images have unavailable leaf grouping information.
Therefore, complete physical-leaf separation cannot be guaranteed.

## 🧠 Machine Learning Models

### 1. Support Vector Machine

- Input image size: 64 × 64 pixels
- RGB pixel feature extraction
- 12,288 input features
- Pixel normalization
- StandardScaler
- LinearSVC
- Regularization parameter: C = 1.0
- Balanced class weights

### 2. MobileNetV3Small

- Input image size: 224 × 224 pixels
- ImageNet pretrained weights
- Transfer learning with frozen base layers
- Random flipping, rotation and zoom
- Global average pooling
- Dense layer with 128 units and ReLU activation
- Dropout: 0.3
- Two-class softmax output
- Adam optimizer
- Learning rate: 0.0001
- Batch size: 32
- Early stopping and model checkpointing

Total parameters: 1,013,234

Trainable parameters: 74,114

Best checkpoint: Epoch 5

## 📈 Final Test Results

Both models were evaluated on the same held-out test set
containing 3,639 images.

| Evaluation Metric | SVM | MobileNetV3Small |
|---|---:|---:|
| Accuracy | **92.69%** | 92.22% |
| Balanced Accuracy | 76.20% | **95.72%** |
| Macro Precision | **78.05%** | 76.92% |
| Macro Recall | 76.20% | **95.72%** |
| Macro F1-score | 77.09% | **82.76%** |

### Model Selection

MobileNetV3Small was selected based on validation macro F1-score
before final test evaluation.

On the test dataset, MobileNetV3Small improved:

- Balanced accuracy by 19.52 percentage points.
- Macro F1-score by 5.67 percentage points.

SVM achieved slightly higher overall accuracy and diseased-leaf
recall. MobileNetV3Small achieved substantially higher healthy-leaf
recall.

## 📉 Performance Visualizations

### Model Comparison

![Model Comparison](https://huggingface.co/godu24/plant-leaf-health-classifier/resolve/main/results/final_model_comparison.png)

### MobileNet Training Accuracy

![Training Accuracy](https://huggingface.co/godu24/plant-leaf-health-classifier/resolve/main/results/mobilenet_accuracy.png)

### MobileNet Training Loss

![Training Loss](https://huggingface.co/godu24/plant-leaf-health-classifier/resolve/main/results/mobilenet_loss.png)

### SVM Confusion Matrix

![SVM Confusion Matrix](https://huggingface.co/godu24/plant-leaf-health-classifier/resolve/main/results/SVM_test_confusion_matrix.png)

### MobileNet Confusion Matrix

![MobileNet Confusion Matrix](https://huggingface.co/godu24/plant-leaf-health-classifier/resolve/main/results/MobileNetV3Small_test_confusion_matrix.png)

### Training Time

![Training Time](https://huggingface.co/godu24/plant-leaf-health-classifier/resolve/main/results/training_time_comparison.png)

SVM and MobileNet were trained using different hardware
(CPU and GPU). Training times are therefore not directly
comparable as algorithm efficiency measurements.

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[Tomato Leaf Image] --> B[Streamlit Application]
    B --> C[SVM Preprocessing]
    B --> D[MobileNet Preprocessing]
    C --> E[SVM Model]
    D --> F[MobileNetV3Small Model]
    G[Hugging Face Model Repository] --> E
    G --> F
    E --> H[Prediction Results]
    F --> H
    H --> I[Model Comparison and Scores]
```

## 💻 Live Application Features

- Tomato leaf image upload.
- Real-time SVM classification.
- Real-time MobileNetV3Small classification.
- Side-by-side model predictions.
- MobileNet softmax scores.
- Model agreement and disagreement information.
- Dataset statistics.
- Model performance comparison.
- Training and evaluation graphs.
- Cloud-hosted model integration.

## 🛠️ Technologies

- Python
- TensorFlow and Keras
- Scikit-learn
- NumPy
- Pandas
- Matplotlib
- Pillow
- Joblib
- Streamlit
- Hugging Face Hub
- GitHub
- Google Colab

## 📁 Repository Structure

```text
Thesis_codes/
├── SVM-Model.py
├── MobileNetV3Small Model.py
├── streamlit_app/
│   ├── app.py
│   ├── requirements.txt
│   └── .gitignore
└── README.md
```

The original thesis scripts are retained for historical reference.
The deployed application uses the newly trained models hosted
on Hugging Face.

## ⚙️ Run the Application Locally

Use Python 3.13.

Clone the repository:

```bash
git clone https://github.com/gowtha369/Thesis_codes.git
cd Thesis_codes
```

Install dependencies:

```bash
python -m pip install -r streamlit_app/requirements.txt
```

Start the application:

```bash
python -m streamlit run streamlit_app/app.py
```

The application downloads the trained models from Hugging Face.

No model retraining is required.

## 🧪 Deployment and Testing

- Models successfully uploaded to Hugging Face.
- Application startup tested in Google Colab.
- Application deployed on Streamlit Community Cloud.
- Live inference tested with healthy and diseased tomato leaves.
- Both models successfully generated predictions.
- MobileNet correctly classified both live test samples.

These two samples are functional deployment tests,
not additional statistical performance measurements.

## ⚠️ Limitations

- The dataset is highly imbalanced.
- Leaf grouping metadata is incomplete.
- Images originate from a controlled dataset.
- Performance on real-world field images is not established.
- The system is designed specifically for tomato leaves.
- Unrelated images are not automatically rejected.
- The system does not identify individual disease types.
- MobileNet scores are not calibrated probabilities.
- Both models may produce incorrect predictions.
- MobileNet has lower diseased-leaf recall than SVM.
- The replacement dataset is not confirmed to be the original
  thesis dataset.

## 🔮 Future Work

- Evaluate real-world agricultural images.
- Extend classification to multiple crops.
- Introduce multiclass disease classification.
- Improve model calibration.
- Add out-of-distribution image detection.
- Publish a complete reproducible training notebook.
- Introduce automated inference and deployment testing.

---

## 📚 Original Thesis Documentation

The following section preserves the original implementation
documentation. Its setup instructions and limitations refer
to the historical thesis scripts, not the deployed experiment.

# 🌿 Plant Leaf Health Classification

A thesis code repository for classifying plant leaf images as **healthy** or **diseased** using two approaches:

- Support Vector Machine (SVM)
- MobileNetV3Small with transfer learning

## 🎯 Project Goal

Explore traditional machine learning and deep learning approaches to binary plant leaf health classification.

Both scripts train a model and produce evaluation results. This repository does not include a complete prediction app.

## 🛠️ Technologies

- Python
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Joblib
- Matplotlib
- Pillow

## 📁 Project Files

| File | Purpose |
|---|---|
| `SVM-Model.py` | Train and evaluate a linear SVM |
| `MobileNetV3Small Model.py` | Train and evaluate a MobileNetV3Small classifier |
| `README.md` | Project overview and setup instructions |

Dataset images must be downloaded separately.

## 🧠 Models

### Support Vector Machine

The SVM script:

1. Resizes images to **64 × 64 pixels**.
2. Converts each image into a flattened pixel vector.
3. Encodes healthy and diseased labels.
4. Combines images from the supplied train and test folders.
5. Creates a new random **80% training / 20% testing** split.
6. Trains a linear SVM with `C=1`.
7. Prints a classification report.
8. Displays a confusion matrix.
9. Attempts to classify one additional image.

### MobileNetV3Small

The deep learning script:

1. Loads images at **224 × 224 pixels**.
2. Uses MobileNetV3Small with pretrained ImageNet weights.
3. Freezes the pretrained base layers.
4. Adds global average pooling and a dense layer with 128 units.
5. Uses a two-class softmax output.
6. Trains with Adam and a learning rate of `0.0001`.
7. Uses a batch size of **32**.
8. Trains for up to **10 epochs**, with early stopping.
9. Prints accuracy and a classification report.
10. Saves the trained model.

The first run may download the pretrained ImageNet weights.

## 📊 Dataset

A replacement dataset for experimentation is available from:

[PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset)

PlantVillage contains folders for different crops and diseases. These folders cannot be used directly with the current binary-classification setup.

### Required Folder Structure

Create these four folders:

| Folder | Contents |
|---|---|
| `plants_data/train/healthy/` | Healthy training images |
| `plants_data/train/diseased/` | Diseased training images |
| `plants_data/test/healthy/` | Healthy testing images |
| `plants_data/test/diseased/` | Diseased testing images |

Place image files directly inside these folders.

For a simple initial experiment, choose one crop and clearly document which disease classes you include.

Keep training and testing images separate. Do not copy the same image into both sets. Where leaf identity is available, keep images of the same leaf in one split.

This replacement dataset is not confirmed to be the dataset originally used for the thesis. New results should be reported as a new experiment.

## 🚀 How to Run

### 1. Download the Code

Select **Code → Download ZIP** on GitHub and extract the ZIP.

Open a terminal in the folder containing the Python scripts.

### 2. Install Dependencies

On Windows:

```bash
py -m pip install numpy joblib matplotlib scikit-learn tensorflow pillow
```

Use a Python version supported by the TensorFlow version you install.

### 3. Update Dataset Paths

The scripts currently expect the dataset on the `E:` drive.

In `SVM-Model.py`, update:

```python
train_healthy = "E:/plants_data/train/healthy"
train_diseased = "E:/plants_data/train/diseased"
test_healthy = "E:/plants_data/test/healthy"
test_diseased = "E:/plants_data/test/diseased"
```

In `MobileNetV3Small Model.py`, update:

```python
train_dir = "E:/plants_data/train"
test_dir = "E:/plants_data/test"
```

Replace these paths with the actual locations on your computer.

### 4. Set the SVM Prediction Image

The SVM script also contains:

```python
image_path = "E:/test.jpg"
```

Replace it with the location of a leaf image you want to classify.

### 5. Run SVM

```bash
py "SVM-Model.py"
```

### 6. Run MobileNetV3Small

```bash
py "MobileNetV3Small Model.py"
```

Run one script at a time. Training time depends on the dataset size and your computer.

## 💾 Generated Files

The scripts save these files in the terminal's current working folder:

| File | Purpose |
|---|---|
| `svm_model.joblib` | Trained SVM |
| `label_encoder.joblib` | SVM class-label mapping |
| `mobilenetv3_model.h5` | Best MobileNet checkpoint selected by validation accuracy |
| `mobilenetv3_model.keras` | MobileNet model saved after training |

The SVM confusion matrix is displayed on screen; the current script does not save it automatically.

## 📈 Evaluation Results

No verified accuracy values are included in this README.

Run the scripts and record the actual results before making a performance comparison.

| Model | Accuracy | Precision / Recall / F1 |
|---|---|---|
| SVM | Not recorded here | Printed by the script |
| MobileNetV3Small | Not recorded here | Printed by the script |

## ⚠️ Current Evaluation Limitations

- The SVM script merges the original training and testing folders before creating a new random split.
- MobileNet uses the test folder for validation, checkpoint selection, early stopping, and final evaluation.
- The two scripts therefore do not currently use the same evaluation procedure.
- MobileNet's reported test accuracy is not an independent held-out result because that data also influences model selection.
- The SVM random split does not explicitly preserve class proportions or group images by leaf.
- Dataset paths are specific to the original computer.
- The SVM uses raw pixel values without feature scaling.
- Predictions are limited to healthy versus diseased; they do not identify a specific disease.

Before a formal thesis comparison, use the same training and untouched test data for both models, with a separate validation set for MobileNet.

## 🔮 Future Improvements

- Use a shared, reproducible dataset split.
- Separate training, validation, and testing data.
- Preserve leaf groups when splitting images.
- Add configurable dataset paths.
- Save evaluation reports and plots.
- Record dataset selections, package versions, and random seeds.
- Add a simple interface for classifying a new leaf image.
- Evaluate performance on images collected outside the training dataset.
