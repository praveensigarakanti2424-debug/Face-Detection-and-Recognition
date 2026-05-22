import os
import cv2
import numpy as np
import pickle

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
MODEL_FILE = os.path.join(BASE_DIR, "trainer.yml")
LABELS_FILE = os.path.join(BASE_DIR, "labels.pickle")


def train():
    if not os.path.exists(DATASET_DIR):
        print("No datasets folder found. Please capture faces first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    current_label = 0
    label_ids = {}
    x_train = []
    y_labels = []

    for root, dirs, files in os.walk(DATASET_DIR):
        for file in files:
            if file.lower().endswith((".png", ".jpg", ".jpeg")):
                path = os.path.join(root, file)
                emp_id = os.path.basename(root)  # folder name as emp_id

                if emp_id not in label_ids:
                    label_ids[emp_id] = current_label
                    current_label += 1

                label = label_ids[emp_id]

                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                x_train.append(img)
                y_labels.append(label)

    if not x_train:
        print("No training images found.")
        return

    recognizer.train(x_train, np.array(y_labels))
    recognizer.save(MODEL_FILE)

    with open(LABELS_FILE, "wb") as f:
        pickle.dump(label_ids, f)

    print("Training complete. Model saved as trainer.yml, labels saved as labels.pickle")


if __name__ == "__main__":
    train()