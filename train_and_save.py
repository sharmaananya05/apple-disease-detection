import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib  # For saving the model

# Define data paths
base_dir = os.path.expanduser("~/Downloads/archive/datasets")
train_dir = os.path.join(base_dir, "train")
test_dir = os.path.join(base_dir, "test")

# Image parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Image preprocessing
datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

train_gen = datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    shuffle=False
)

test_gen = datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='sparse',
    shuffle=False
)

# Load VGG16 without top layer
vgg = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
vgg.summary()  # ✅ Show model summary

# Extract features
def extract_features(generator, model):
    features = model.predict(generator, verbose=1)
    features_flattened = features.reshape((features.shape[0], -1))
    return features_flattened, generator.classes

print("[INFO] Extracting train features...")
X_train, y_train = extract_features(train_gen, vgg)

print("[INFO] Extracting test features...")
X_test, y_test = extract_features(test_gen, vgg)

# Train Random Forest
print("[INFO] Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Save the trained RF model (optional)
joblib.dump(rf, "random_forest_model.pkl")

# Evaluate
print("[INFO] Evaluating on test data...")
y_pred = rf.predict(X_test)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=test_gen.class_indices.keys()))

print("Accuracy:", accuracy_score(y_test, y_pred))

# Plot confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=test_gen.class_indices.keys(),
            yticklabels=test_gen.class_indices.keys(),
            cmap='Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# Optional: Plot feature importance (can be large, so show top N)
importances = rf.feature_importances_
indices = np.argsort(importances)[-20:][::-1]  # Top 20 important features

plt.figure(figsize=(12, 6))
plt.title("Top 20 Random Forest Feature Importances")
plt.bar(range(len(indices)), importances[indices])
plt.xlabel("Feature Index")
plt.ylabel("Importance Score")
plt.tight_layout()
plt.show()