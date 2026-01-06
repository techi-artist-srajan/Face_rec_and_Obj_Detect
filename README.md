# Face Recognition & Object Detection Application

A real-time face recognition and object detection system using InsightFace and YOLOv8, with a modern Flask web dashboard.

## Features

- **Face Registration**: Capture 20 sample images via webcam and register new persons
- **Face Recognition**: Real-time face detection and recognition using InsightFace (buffalo_sc model)
- **Object Detection**: Real-time object detection using YOLOv8 nano model
- **Web Dashboard**: Modern, responsive Flask-based web interface with live camera feed

## Requirements

- Python 3.8+
- Webcam/Camera
- CPU (no GPU required)

## Installation

1. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Start the Web Dashboard

```bash
python app.py
```

Then open http://localhost:5000 in your browser.

### Command Line Tools

**Register a new person (CLI)**:
```bash
python face_registration.py --samples 20
```

**Compute embeddings after adding faces**:
```bash
python face_recognition.py --compute
```

**Test face recognition only**:
```bash
python face_recognition.py --test
```

**Test object detection only**:
```bash
python object_detection.py --test
```

## Project Structure

```
├── app.py                # Flask web application
├── face_recognition.py   # InsightFace face recognition
├── face_registration.py  # Face capture and registration
├── object_detection.py   # YOLOv8 object detection
├── utils.py              # Shared utilities
├── requirements.txt      # Python dependencies
├── templates/
│   └── index.html        # Web dashboard template
├── static/
│   └── style.css         # Dashboard styling
├── faces/                # Stored face images (auto-created)
└── embeddings/           # Face embeddings (auto-created)
```

## How It Works

1. **Registration**: The system captures 20 images of your face, saves them in `faces/{name}/`, then computes face embeddings using InsightFace.

2. **Recognition**: During live detection, faces are detected and their embeddings are compared against stored embeddings using cosine similarity. Matches above 40% similarity threshold are recognized.

3. **Object Detection**: YOLOv8 nano model runs simultaneously to detect common objects in the camera feed.

## Color Coding

- **Green box**: Recognized face with name and confidence %
- **Red box**: Unknown face with confidence %
- **Orange box**: Detected objects with label and confidence %
