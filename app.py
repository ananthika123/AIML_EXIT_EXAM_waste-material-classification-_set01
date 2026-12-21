import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "garbage_classifier.keras"
LABELS_PATH = APP_DIR / "garbage_classes.json"
IMAGE_SIZE = 224

# Replace these examples with your municipality's recycling instructions.
BIN_GUIDANCE = {
    "cardboard": "Use the cardboard or paper recycling bin. Flatten boxes.",
    "glass": "Use the glass recycling bin, if available.",
    "metal": "Use the metal or cans recycling bin.",
    "paper": "Use the paper recycling bin. Keep it clean and dry.",
    "plastic": "Use the plastics recycling bin, if accepted locally.",
    "trash": "Use the general-waste bin.",
}


def display_name(label):
    label = label.lower().strip()
    if label in {"gals", "glass"}:
        return "Glass"
    return label.title()


@st.cache_resource
def load_model_and_labels():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Class labels file not found: {LABELS_PATH}")

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(LABELS_PATH, "r") as file:
        labels = json.load(file)

    if not labels:
        raise ValueError("The class labels file is empty.")

    return model, labels


def predict_image(image, model, labels):
    image = image.convert("RGB")
    image_tensor = tf.convert_to_tensor(np.asarray(image), dtype=tf.float32)

    # Match the training preprocessing: pad to a square and normalize to [0, 1].
    image_tensor = tf.image.resize_with_pad(
        image_tensor, IMAGE_SIZE, IMAGE_SIZE
    )
    image_tensor = image_tensor / 255.0
    image_tensor = tf.expand_dims(image_tensor, axis=0)

    probabilities = model.predict(image_tensor, verbose=0)[0]

    if len(probabilities) != len(labels):
        raise ValueError(
            "Model output count does not match the saved class labels."
        )

    return int(np.argmax(probabilities)), probabilities


st.set_page_config(
    page_title="Smart City Waste Classifier",
    page_icon="♻️",
    layout="centered",
)

st.title("♻️ Smart City Waste Classifier")
page = st.sidebar.radio("Navigate", ["Home", "Predict", "About"])

if page == "Home":
    st.header("Project overview")
    st.write(
        "This application classifies an uploaded waste-item image and suggests "
        "a bin category."
    )
    st.write("The six categories are cardboard, glass, metal, paper, plastic, and trash.")
    st.info(
        "This is a demo. Follow local recycling rules, especially for "
        "hazardous or contaminated items."
    )

elif page == "Predict":
    st.header("Classify a waste item")
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)

        try:
            model, labels = load_model_and_labels()
            predicted_index, probabilities = predict_image(image, model, labels)

            raw_label = labels[predicted_index].lower().strip()
            category = "glass" if raw_label == "gals" else raw_label
            confidence = float(probabilities[predicted_index])

            st.subheader(f"Predicted category: {display_name(raw_label)}")
            st.metric("Model confidence", f"{confidence:.1%}")

            if confidence < 0.50:
                st.warning(
                    "The prediction is uncertain. Check the item manually "
                    "before choosing a bin."
                )
            else:
                st.success(
                    BIN_GUIDANCE.get(
                        category,
                        "Check your municipality's recycling guide for this item.",
                    )
                )

            probability_df = pd.DataFrame({
                "Class": [display_name(label) for label in labels],
                "Probability": probabilities.astype(float),
            }).sort_values("Probability", ascending=False)

            st.subheader("Probability across all classes")
            st.bar_chart(probability_df.set_index("Class"))

            display_df = probability_df.copy()
            display_df["Probability"] = display_df["Probability"].map(
                lambda value: f"{value:.1%}"
            )
            st.dataframe(display_df, hide_index=True, use_container_width=True)

            st.caption(
                "Confidence is the model's predicted probability, not a "
                "guarantee that the prediction is correct."
            )

        except (FileNotFoundError, ValueError, OSError) as error:
            st.error(f"Could not make a prediction: {error}")

elif page == "About":
    st.header("Dataset and model details")

    st.subheader("Dataset")
    st.write(
        "The dataset contains 2,527 readable images across six classes. "
        "Images are 512 × 384 pixels on average and use RGB color."
    )
    st.write(
        "Class counts: cardboard 403, glass 501, metal 410, paper 594, "
        "plastic 482, trash 137."
    )
    st.write(
        "The dataset is imbalanced, with trash as the minority class. "
        "Training used stratified train, validation, and test splits."
    )

    st.subheader("Model")
    st.write(
        "A custom CNN predicts the six categories. Images are resized with "
        "padding to 224 × 224 pixels and normalized to [0, 1]. Training used "
        "augmentation and class weights."
    )
    st.caption(
        "Validate the model on real camera images before using it in a smart bin."
    )
