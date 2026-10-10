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
