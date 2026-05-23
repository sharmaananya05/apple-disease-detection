# Apple Disease Detection using CNN + Random Forest

## Project Overview
This project detects apple leaf diseases using:
- VGG16 CNN for feature extraction
- Random Forest for classification

## Diseases Detected
- Apple Scab
- Black Rot
- Cedar Apple Rust
- Healthy

## Technologies Used
- Python
- TensorFlow / Keras
- Scikit-learn
- NumPy
- Matplotlib
- Seaborn

## Model Performance
Accuracy achieved: ~96%

## Dataset Structure
datasets/
│
├── train/
├── test/

## How to Run

Install dependencies:

```bash
pip install tensorflow scikit-learn matplotlib seaborn numpy joblib
```

Run training:

```bash
python train_and_save.py
```

Run evaluation:

```bash
python loss_accuracy.py
```

## Output
- Classification Report
- Confusion Matrix
- Accuracy Graphs
- Saved Random Forest Model (.pkl)

## Future Improvements
- Streamlit Web App
- Real-time prediction
- Mobile deployment
- More disease classes