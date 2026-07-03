import cv2
import numpy as np
import easyocr

from campus_traffic.config import OCR_GPU, OCR_CONFIDENCE_MIN, MIN_GROUP_SCORE
from campus_traffic.pipeline.normalizer import (
    clean_plate,
    plate_similarity,
)

_reader = easyocr.Reader(["en"], gpu=OCR_GPU)


# =============================================================================
#  Validacija
# =============================================================================

def is_valid_plate(text: str) -> bool:
    text = clean_plate(text)

    if len(text) < 5 or len(text) > 10:
        return False

    letters = sum(c.isalpha() for c in text)
    digits = sum(c.isdigit() for c in text)

    if letters < 1 or digits < 3:
        return False

    if len(set(text)) < 3:
        return False

    return True


# =============================================================================
#  Preprocessing
# =============================================================================

def preprocess_plate_for_ocr(plate_crop: np.ndarray) -> list[np.ndarray]:
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    if w < 260:
        scale = 260 / w
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    denoised = cv2.bilateralFilter(enhanced, 7, 50, 50)

    sharpen_kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])
    sharpened = cv2.filter2D(denoised, -1, sharpen_kernel)

    return [
        gray,
        enhanced,
        denoised,
        sharpened
    ]


# =============================================================================
#  OCR
# =============================================================================

def run_ocr(plate_crop: np.ndarray) -> list[dict]:
    """
    OCR nad jednom tablicom.
    Pokreće OCR nad 3 preprocessing varijante i vraća filtrirane rezultate.
    """

    processed_images = preprocess_plate_for_ocr(plate_crop)

    results = []

    for processed in processed_images:
        ocr_items = _reader.readtext(
            processed,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            detail=1,
            paragraph=False,
            width_ths=0.5,
            height_ths=0.6,
        )

        for item in ocr_items:
            text = clean_plate(item[1])
            confidence = item[2]

            if confidence < OCR_CONFIDENCE_MIN:
                continue

            if not is_valid_plate(text):
                continue

            results.append({
                "text": text,
                "confidence": confidence
            })

    return results


# =============================================================================
#  Voting / grupiranje
# =============================================================================

def group_ocr_results(results: list[dict]) -> dict | None:
    """
    Grupira slična očitavanja i vraća najbolji OCR consensus.
    """

    groups = []

    for item in results:
        text = item["text"]
        added = False

        for group in groups:
            if plate_similarity(text, group["representative"]) >= MIN_GROUP_SCORE:
                group["items"].append(item)

                if item["confidence"] > group["best"]["confidence"]:
                    group["best"] = item
                    group["representative"] = item["text"]

                added = True
                break

        if not added:
            groups.append({
                "representative": text,
                "best": item,
                "items": [item],
            })

    if not groups:
        return None

    for group in groups:
        vote_count = len(group["items"])
        avg_confidence = sum(i["confidence"] for i in group["items"]) / vote_count

        group["vote_count"] = vote_count
        group["avg_confidence"] = avg_confidence
        group["score"] = vote_count * 0.7 + avg_confidence * 0.3

    groups.sort(
        key=lambda g: g["score"],
        reverse=True
    )

    best = groups[0]["best"]
    best["vote_count"] = groups[0]["vote_count"]
    best["avg_confidence"] = groups[0]["avg_confidence"]

    return best


# Backward compatibility:
# Ako negdje u kodu još importuje similarity iz ocr.py, neka radi.
similarity = plate_similarity