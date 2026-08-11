import os
import numpy as np
import joblib

from PIL import Image
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


DATASET_PATH = "dataset"
MODEL_PATH = "models/plant_disease_model.pkl"

IMAGE_SIZE = (32, 32)


def load_dataset():

    X = []
    y = []

    if not os.path.exists(DATASET_PATH):
        print("Dataset folder not found.")
        return np.array([]), np.array([])

    classes = sorted(
        [
            folder
            for folder in os.listdir(DATASET_PATH)
            if os.path.isdir(os.path.join(DATASET_PATH, folder))
        ]
    )

    print("Classes found:", classes)

    for class_name in classes:

        class_path = os.path.join(DATASET_PATH, class_name)

        for filename in os.listdir(class_path):

            file_path = os.path.join(class_path, filename)

            try:

                image = Image.open(file_path).convert("RGB")

                image = image.resize(IMAGE_SIZE)

                image_array = np.array(image)

                # Normalize pixels
                image_array = image_array / 255.0

                # Flatten image
                features = image_array.flatten()

                X.append(features)
                y.append(class_name)

            except Exception as e:

                print("Skipping:", filename, e)

    return np.array(X), np.array(y)


def main():

    print("=" * 60)
    print("PLANT DISEASE MLP TRAINING")
    print("=" * 60)

    X, y = load_dataset()

    if len(X) == 0:
        print("No images found.")
        return

    print("Total images:", len(X))
    print("Input features:", X.shape[1])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # -----------------------------------------------------
    # MLP Neural Network
    # -----------------------------------------------------

    model = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),

        (
            "mlp",
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                solver="adam",
                learning_rate_init=0.001,
                max_iter=100,
                batch_size=32,
                random_state=42,
                early_stopping=True
            )
        )
    ])

    print("\nTraining neural network...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\nAccuracy:", round(accuracy * 100, 2), "%")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved to:")
    print(MODEL_PATH)


if __name__ == "__main__":
    main()