import numpy as np
import os

import tensorflow as tf
from tensorflow.keras.datasets import cifar10      # type: ignore
from tensorflow.keras.models import load_model     # type: ignore
from tensorflow.keras.utils import to_categorical  # type: ignore


class CifarClassifier:
    def __init__(self) -> None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(current_dir, 'cifar.h5')
        self.model = load_model(model_path)

    def predict(self, img: np.ndarray) -> int:
        normalized = img.astype("float32") / 255
        tensor = tf.convert_to_tensor([normalized], dtype=tf.float32)
        predictions = self.model(tensor).numpy()
        predicted_label = np.argmax(predictions)
        return predicted_label, predictions[0]

    def predict_batch(self, imgs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        normalized = imgs.astype("float32") / 255
        predictions = self.model.predict(normalized, batch_size=128, verbose=0)
        return np.argmax(predictions, axis=1)


def load_data(train: bool, classifier, shuffle=True):
    (X_train, y_train), (X_test, y_test) = cifar10.load_data()
    y_train = to_categorical(y_train, num_classes=10)
    y_test = to_categorical(y_test, num_classes=10)

    x_data, y_data = X_train, y_train
    if not train:
        x_data, y_data = X_test, y_test

    return filter_data(x_data, y_data, classifier)


def filter_data(X_data, y_data, classifier):
    true_labels = np.argmax(y_data, axis=1)
    predicted_labels = classifier.predict_batch(X_data)
    # & (true_labels == predicted_labels) &
    filter_indices = (true_labels == 0) & (true_labels == predicted_labels)
    correct = np.sum(filter_indices)
    acc = 100*np.mean(filter_indices)

    print(f"Accuracy: {correct}/{len(y_data)} ({acc:.2f})%")
    x_filtered = X_data[filter_indices]
    y_filtered = true_labels[filter_indices]
    return x_filtered, y_filtered
