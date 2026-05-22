import os
import cv2
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")
EMP_FILE = os.path.join(BASE_DIR, "employees.xlsx")

# Use Haar cascade from OpenCV
CASCADE_PATH = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")


def get_employee(emp_id):
    if not os.path.exists(EMP_FILE):
        print("employees.xlsx not found. Please register employees using app.py first.")
        return None
    df = pd.read_excel(EMP_FILE)
    row = df[df["emp_id"].astype(str) == str(emp_id)]
    if row.empty:
        return None
    return row.iloc[0]


def main():
    emp_id = input("Enter Employee ID to capture faces: ").strip()
    emp = get_employee(emp_id)
    if emp is None:
        print("Employee ID not found in employees.xlsx.")
        return

    name = emp["name"]
    print(f"Capturing faces for {name} (ID: {emp_id})")

    os.makedirs(DATASET_DIR, exist_ok=True)
    emp_dir = os.path.join(DATASET_DIR, str(emp_id))
    os.makedirs(emp_dir, exist_ok=True)

    face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
    cap = cv2.VideoCapture(0)

    count = 0
    max_images = 50  # number of samples to capture

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to access camera.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            face_img = gray[y:y + h, x:x + w]
            face_img = cv2.resize(face_img,(200,200))
            img_path = os.path.join(emp_dir, f"{emp_id}_{count}.jpg")
            cv2.imwrite(img_path, face_img)

            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)
            cv2.putText(frame, f"Captured: {count}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("Capture Faces - Press q to quit", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        if count >= max_images:
            print("Finished capturing images.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()