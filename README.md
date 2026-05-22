# Face Recognition Door Camera

This repository contains a face-recognition based door camera project. It includes scripts to capture faces, train a recognition model, and run a simple app that uses the trained model to identify people and handle unknown faces.

Project layout
- `app.py` — main application / server (web or local UI entrypoint)
- `main.py` — alternate entrypoint or orchestration script
- `capture_faces.py` — utility to capture and save face images into `datasets/`
- `train_model.py` — trains the recognizer using images in `datasets/`
- `door_camera.py` — camera logic for live recognition and handling unknown faces
- `trainer.yml` — trained model / recognizer output file
- `datasets/` — directory containing subfolders of labeled face images (e.g., `datasets/105/`)
- `templates/` — HTML templates used by the web UI (`base.html`, `register.html`, `success.html`)
- `unknown_faces/` — folder where unknown face captures are stored

Prerequisites
- Python 3.8+ recommended
- Common Python packages: `opencv-python`, `numpy`, `Flask` (if using the web UI), and `dlib`/`face_recognition` depending on implementation choices.

Install

1. Create a virtual environment (recommended):

```bash
python -m venv venv
venv\Scripts\activate     # Windows
source venv/bin/activate  # macOS / Linux
```

2. Install dependencies (example):

```bash
pip install opencv-python numpy Flask
# If the project uses the `face_recognition` library, you may need:
pip install dlib face_recognition
```

Quick usage

- Capture faces for a subject:

```bash
python capture_faces.py
# Follow prompts or modify the script to specify subject ID and number of images.
```

- Train the model from the `datasets/` directory:

```bash
python train_model.py
# This should produce or update `trainer.yml` or other model files used by the app.
```

- Run the application / camera:

```bash
python app.py
# or
python main.py
```

Notes and tips
- Check `datasets/` to ensure subfolders are named by subject IDs (e.g., `datasets/105/`).
- Review `templates/` if you are using the web UI; adjust routes in `app.py` or `main.py` accordingly.
- If face detection accuracy is low, try capturing more varied face images (angles, lighting) and re-training.

Further improvements
- Create a `requirements.txt` with pinned dependencies: `pip freeze > requirements.txt`.
- Add CLI flags to `capture_faces.py` and `train_model.py` for non-interactive use.
- Add a short CONTRIBUTING.md and automated tests if you plan to share or extend the project.

License
- Add a license file if you plan to share the code publicly.

Questions or changes
- Tell me if you want the README expanded with exact command-line flags, sample screenshots, or a `requirements.txt` added.
