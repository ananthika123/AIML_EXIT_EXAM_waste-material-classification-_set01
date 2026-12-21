# Waste Material Classification

## Project overview
This project demonstrates an image classifier for a municipal smart-bin
recycling system. Upload an image to predict its waste category, view the
prediction confidence and class probabilities, and see suggested bin guidance.

The model predicts six categories: cardboard, glass, metal, paper, plastic,
and trash.

## Dataset
The dataset contains 2,527 readable RGB images.

| Category | Images |
|---|---:|
| Cardboard | 403 |
| Glass | 501 |
| Metal | 410 |
| Paper | 594 |
| Plastic | 482 |
| Trash | 137 |

The classes are imbalanced, with trash as the minority class. Images are
512 × 384 pixels on average.

## Model and preprocessing
The trained model is saved as `garbage_classifier.keras`.
Class names and their output order are saved in `garbage_classes.json`.

The app converts images to RGB, resizes them with padding to 224 × 224 pixels,
and scales pixel values to the range [0, 1].

## Project files
- `app.py` — Streamlit demo application
- `garbage_classifier.keras` — trained image-classification model
- `garbage_classes.json` — class labels in model output order
- `requirements.txt` — Python package dependencies
- `screenshots/` — dataset preview, class distribution, and augmented samples

Keep the model and JSON file in the same folder as `app.py`.

## Run locally
1. Install Python.
2. Open a terminal in the project folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
