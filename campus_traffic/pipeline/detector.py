import cv2
import numpy as np
from ultralytics import YOLO
from campus_traffic.config import PLATE_MODEL_PATH, PLATE_MODEL_CONFIDENCE

_plate_model = YOLO(PLATE_MODEL_PATH)


def detect_plates_in_frame(frame: np.ndarray) -> list[dict]:
    """
    Detektuje tablice direktno na frame-u.
    Ne koristi YOLO vehicle model.
    Brže je i pogodnije za rampu/kampus kameru.
    """

    results = []

    plate_results = _plate_model(
        frame,
        conf=PLATE_MODEL_CONFIDENCE,
        verbose=False,
        imgsz=640
    )

    for result in plate_results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])

            padding = 8

            x1 = max(x1 - padding, 0)
            y1 = max(y1 - padding, 0)
            x2 = min(x2 + padding, frame.shape[1])
            y2 = min(y2 + padding, frame.shape[0])

            plate_crop = frame[y1:y2, x1:x2].copy()

            if plate_crop.size == 0:
                continue

            h, w = plate_crop.shape[:2]
            aspect_ratio = w / h if h > 0 else 0

            if aspect_ratio < 1.5:
                continue

            if w < 40:
                continue

            results.append({
                "plate_crop": plate_crop,
                "vehicle_type": "vehicle",
                "plate_confidence": confidence,
                "bbox": (x1, y1, x2, y2)
            })

    return results