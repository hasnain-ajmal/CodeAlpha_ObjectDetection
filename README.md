# CodeAlpha_ObjectDetection

**Task 4 — Object Detection and Tracking** | CodeAlpha Artificial Intelligence Internship

Real-time object detection and multi-object tracking from a webcam or video file using
a pre-trained YOLOv8 model and OpenCV. Each detected object gets a bounding box, class
label, confidence score, and a persistent tracking ID.

## Features

- Real-time video input from **webcam** or **video file** (OpenCV)
- Detection with a **pre-trained YOLOv8** model (auto-downloads on first run)
- **Multi-object tracking** via built-in ByteTrack — persistent IDs across frames
- Bounding boxes with class name, confidence, and tracking ID
- Optional: save the annotated output to `output.mp4`

## Tech Stack

- Python 3
- Ultralytics YOLOv8 (detection + ByteTrack tracking)
- OpenCV (video capture and drawing)

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run on your webcam:
   ```bash
   python detect_and_track.py
   ```

   Run on a video file:
   ```bash
   python detect_and_track.py --source path/to/video.mp4
   ```

   Save the annotated output:
   ```bash
   python detect_and_track.py --source video.mp4 --save
   ```

Press **q** in the video window to quit.

## Options

| Flag        | Default        | Description                                  |
|-------------|----------------|----------------------------------------------|
| `--source`  | `0`            | Webcam index or video file path              |
| `--model`   | `yolov8n.pt`   | YOLO weights (n=nano/fast, s/m/l = larger)   |
| `--conf`    | `0.4`          | Detection confidence threshold               |
| `--save`    | off            | Save annotated video to `output.mp4`         |

## How It Works

1. OpenCV reads frames from the webcam or video.
2. YOLOv8 detects objects in each frame.
3. ByteTrack assigns and maintains a unique ID per object across frames.
4. Boxes, labels, and IDs are drawn and displayed live.

> The first run downloads the `yolov8n.pt` weights (a few MB). A GPU speeds things up
> but is not required — the nano model runs on CPU.

## Author

Hasnain Ajmal — CodeAlpha AI Intern
