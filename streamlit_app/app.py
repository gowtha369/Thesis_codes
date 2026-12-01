
import streamlit as st
import numpy as np
import tensorflow as tf
import joblib
from PIL import Image
from huggingface_hub import hf_hub_download

st.set_page_config(
    page_title="Plant Leaf Health Classification",
    page_icon="🌿",
    layout="wide"
)

REPO_ID = "godu24/plant-leaf-health-classifier"
CLASS_NAMES = ["Healthy", "Diseased"]


@st.cache_resource
def load_models():

    svm_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="models/svm_model.joblib"
    )

    mobile_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="models/mobilenet_best.keras"
    )

    svm = joblib.load(svm_path)

    mobile = tf.keras.models.load_model(
        mobile_path,
        compile=False
    )

    return svm, mobile


def predict_leaf(image, svm, mobile):

    image = image.convert("RGB")

    # SVM preprocessing
    svm_image = image.resize((64, 64))

    svm_features = (
        np.asarray(svm_image, dtype=np.float32)
        .reshape(1, -1) / 255.0
    )

    svm_prediction = int(
        svm.predict(svm_features)[0]
    )

    # MobileNet preprocessing
    mobile_image = tf.convert_to_tensor(
        np.asarray(image)
    )

    mobile_image = tf.image.resize(
        mobile_image, (224, 224)
    )

    mobile_image = tf.cast(
        mobile_image, tf.float32
    )

    mobile_image = tf.expand_dims(
        mobile_image, axis=0
    )

    scores = mobile.predict(
        mobile_image, verbose=0
    )[0]

    mobile_prediction = int(np.argmax(scores))

    return svm_prediction, mobile_prediction, scores


# Application header
st.title("🌿 Plant Leaf Health Classification")

st.write(
    "A comparative machine learning and deep learning "
    "system for identifying healthy and diseased tomato leaves."
)

st.sidebar.header("About the Project")

st.sidebar.write("""
This project compares two trained classification models:

- Support Vector Machine
- MobileNetV3Small
- PlantVillage dataset
- Transfer learning
- Class imbalance handling
""")

st.sidebar.markdown(
    "[Hugging Face Models]"
    "(https://huggingface.co/godu24/plant-leaf-health-classifier)"
)

st.sidebar.markdown(
    "[GitHub Repository]"
    "(https://github.com/gowtha369/Thesis_codes)"
)

with st.spinner("Loading trained models..."):
    svm, mobile = load_models()

# Dataset statistics
st.subheader("Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Images", "17,592")
c2.metric("Training", "11,155")
c3.metric("Validation", "2,798")
c4.metric("Testing", "3,639")

st.divider()

# Image upload
st.subheader("Leaf Health Prediction")

uploaded_file = st.file_uploader(
    "Upload a tomato leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception:
        st.error("Unable to read this image.")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.image(
            image,
            caption="Uploaded Tomato Leaf",
            width=350
        )

    with col2:

        if st.button(
            "Analyze Leaf",
            type="primary"
        ):

            with st.spinner("Analyzing image..."):

                svm_pred, mobile_pred, scores = predict_leaf(
                    image, svm, mobile
                )

            st.subheader("Prediction Results")

            st.metric(
                "SVM Prediction",
                CLASS_NAMES[svm_pred]
            )

            st.metric(
                "MobileNetV3Small Prediction",
                CLASS_NAMES[mobile_pred]
            )

            st.subheader("MobileNet Model Scores")

            for i, name in enumerate(CLASS_NAMES):

                score = float(scores[i])

                st.write(f"{name}: {score * 100:.2f}%")

                st.progress(
                    min(1.0, max(0.0, score))
                )

            if svm_pred == mobile_pred:
                st.success("Both models agree.")
            else:
                st.warning("The models disagree.")

            st.caption(
                "Model scores are not calibrated probabilities."
            )

st.divider()

# Model comparison
st.subheader("Final Test Performance")

st.table({
    "Metric": [
        "Accuracy",
        "Balanced Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1-score",
        "Observed Training Time"
    ],
    "SVM": [
        "92.69%",
        "76.20%",
        "78.05%",
        "76.20%",
        "77.09%",
        "38.26 min"
    ],
    "MobileNetV3Small": [
        "92.22%",
        "95.72%",
        "76.92%",
        "95.72%",
        "82.76%",
        "2.72 min"
    ]
})

st.caption(
    "SVM was trained on CPU and MobileNet on GPU. "
    "Training times are not directly comparable."
)

st.subheader("Performance Visualization")

graphs = [
    (
        "Model Comparison",
        "results/final_model_comparison.png"
    ),
    (
        "Training Accuracy",
        "results/mobilenet_accuracy.png"
    ),
    (
        "Training Loss",
        "results/mobilenet_loss.png"
    ),
    (
        "Training Time",
        "results/training_time_comparison.png"
    )
]

for start in range(0, len(graphs), 2):

    columns = st.columns(2)

    for column, (title, filename) in zip(
        columns, graphs[start:start + 2]
    ):

        with column:

            graph_path = hf_hub_download(
                repo_id=REPO_ID,
                filename=filename
            )

            st.image(
                graph_path,
                caption=title
            )

st.divider()

st.subheader("Limitations")

st.info("""
- Only tomato leaves are supported.
- Non-tomato images are not automatically rejected.
- Real-world agricultural performance is not validated.
- Physical leaf grouping metadata is incomplete.
- MobileNet has lower diseased recall than SVM.
- This is a reconstructed thesis experiment using
  a replacement dataset.
- Intended for educational and research purposes.
""")
