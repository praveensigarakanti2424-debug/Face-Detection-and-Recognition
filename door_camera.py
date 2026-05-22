import os
from datetime import datetime
import pickle

import cv2
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_FILE = os.path.join(BASE_DIR, "trainer.yml")
LABELS_FILE = os.path.join(BASE_DIR, "labels.pickle")

EMP_FILE = os.path.join(BASE_DIR, "employees.xlsx")
ATTEND_FILE = os.path.join(BASE_DIR, "attendance.xlsx")
UNAUTH_FILE = os.path.join(BASE_DIR, "unauthorized.xlsx")

UNKNOWN_DIR = os.path.join(BASE_DIR, "unknown_faces")

CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")


def load_employees():
    if not os.path.exists(EMP_FILE):
        print("employees.xlsx not found. Please register employees first.")
        return None
    return pd.read_excel(EMP_FILE)


def init_excel_files():
    if not os.path.exists(ATTEND_FILE):
        df = pd.DataFrame(columns=["emp_id", "name", "date", "time"])
        df.to_excel(ATTEND_FILE, index=False)

    if not os.path.exists(UNAUTH_FILE):
        df = pd.DataFrame(columns=["image_file", "date", "time"])
        df.to_excel(UNAUTH_FILE, index=False)


def mark_attendance(emp_id, name):
    init_excel_files()
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    df = pd.read_excel(ATTEND_FILE)
    new_row = {"emp_id": emp_id, "name": name, "date": date_str, "time": time_str}
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_excel(ATTEND_FILE, index=False)
    print(f"[ATTENDANCE] {emp_id} - {name} at {date_str} {time_str}")


def log_unauthorized(image):
    os.makedirs(UNKNOWN_DIR, exist_ok=True)
    init_excel_files()

    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H-%M-%S")

    filename = f"unknown_{date_str}_{time_str}.jpg"
    filepath = os.path.join(UNKNOWN_DIR, filename)
    cv2.imwrite(filepath, image)

    df = pd.read_excel(UNAUTH_FILE)
    new_row = {"image_file": filename, "date": date_str, "time": time_str.replace("-", ":")}
    df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    df.to_excel(UNAUTH_FILE, index=False)
    print(f"[UNAUTHORIZED] Saved image {filename}")


def main():
    # Load employees
    employees_df = load_employees()
    if employees_df is None:
        return

    # Load model and labels
    if not os.path.exists(MODEL_FILE) or not os.path.exists(LABELS_FILE):
        print("Model or labels not found. Please run train_model.py first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)

    with open(LABELS_FILE, "rb") as f:
        label_ids = pickle.load(f)

    # reverse mapping: label -> emp_id
    id_to_emp = {v: k for k, v in label_ids.items()}

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    cap = cv2.VideoCapture(0)

    print("Starting door camera. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to access camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 3)

        authorized_detected = False

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y + h, x:x + w]
            roi_gray = cv2.resize(roi_gray,(200,200))

            # Predict
            label, confidence = recognizer.predict(roi_gray)
            # For LBPH, LOWER confidence = better match
            threshold = 45 # you can adjust this

            if confidence < threshold and label in id_to_emp:
                emp_id = id_to_emp[label]
                row = employees_df[employees_df["emp_id"].astype(str) == str(emp_id)]

                if not row.empty:
                    name = row.iloc[0]["name"]
                else:
                    name = "Unknown_person"

                text = f"Authorized: {name}"
                color = (0, 255, 0)
                authorized_detected = True

                # Mark attendance
                mark_attendance(emp_id, name)
            else:
                text = "UNAUTHORIZED"
                color = (0, 0, 255)
                # Log unauthorized with cropped face
                face_img = frame[y:y + h, x:x + w]
                log_unauthorized(face_img)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, text, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if authorized_detected:
            cv2.putText(frame, "ACCESS GRANTED", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "ACCESS CONTROL ACTIVE", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        cv2.imshow("Secure Room Camera - Press q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()