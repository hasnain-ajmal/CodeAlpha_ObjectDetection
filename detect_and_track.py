"""
CodeAlpha Internship - Task 4: Object Detection and Tracking
Real-time object detection + multi-object tracking with YOLOv8 and OpenCV.

- Reads from a webcam or a video file (OpenCV).
- Uses a pre-trained YOLOv8 model for detection.
- Uses YOLO's built-in tracker (ByteTrack) to assign a persistent ID to each object.
- Draws bounding boxes, class labels, confidence, and tracking IDs in real time.

Usage:
    python detect_and_track.py                 # webcam (default camera 0)
    python detect_and_track.py --source 0      # webcam by index
    python detect_and_track.py --source video.mp4   # a video file
    python detect_and_track.py --save          # also save annotated output to output.mp4

Press 'q' in the video window to quit.

Author: Hasnain Ajmal
"""

import argparse

import cv2
from ultralytics import YOLO


# A reproducible color per tracking ID so each tracked object keeps its color.
def color_for_id(track_id):
    track_id = int(track_id)
    return (
        (37 * track_id) % 255,
        (17 * track_id) % 255,
        (29 * track_id + 90) % 255,
    )


def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 object detection & tracking")
    p.add_argument("--source", default="0",
                   help="Webcam index (e.g. 0) or path to a video file.")
    p.add_argument("--model", default="yolov8n.pt",
                   help="YOLO model weights (yolov8n.pt is small & fast; auto-downloads).")
    p.add_argument("--conf", type=float, default=0.4,
                   help="Confidence threshold (0-1).")
    p.add_argument("--save", action="store_true",
                   help="Save annotated video to output.mp4.")
    return p.parse_args()


def main():
    args = parse_args()

    # "0" -> webcam index 0; otherwise treat as a file path.
    source = int(args.source) if args.source.isdigit() else args.source

    print("Loading YOLO model (downloads automatically the first time)...")
    model = YOLO(args.model)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: could not open video source '{args.source}'.")
        return

    writer = None
    if args.save:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter("output.mp4", fourcc, fps, (width, height))

    print("Running... press 'q' in the window to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # persist=True keeps track IDs consistent across frames.
        results = model.track(frame, persist=True, conf=args.conf,
                              tracker="bytetrack.yaml", verbose=False)

        boxes = results[0].boxes
        if boxes is not None and boxes.id is not None:
            ids = boxes.id.cpu().numpy().astype(int)
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            classes = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()

            for (x1, y1, x2, y2), tid, cls, conf in zip(xyxy, ids, classes, confs):
                color = color_for_id(tid)
                label = f"{model.names[cls]} #{tid} {conf:.2f}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
                cv2.putText(frame, label, (x1 + 2, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow("CodeAlpha - Object Detection & Tracking", frame)
        if writer is not None:
            writer.write(frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer is not None:
        writer.release()
        print("Saved annotated video to output.mp4")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
