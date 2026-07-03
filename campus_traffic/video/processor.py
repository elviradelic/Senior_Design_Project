import cv2
import numpy as np
from campus_traffic.config import (
    PROCESS_EVERY_N_FRAMES,
    FRAME_RESIZE_WIDTH,
    ROI_CONFIG,
)
from campus_traffic.pipeline.detector import detect_plates_in_frame
from campus_traffic.pipeline.ocr import run_ocr, group_ocr_results, similarity


# =============================================================================
#  Frame helpers
# =============================================================================

def resize_frame(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= width:
        return frame
    scale = width / w
    return cv2.resize(frame, (width, int(h * scale)), interpolation=cv2.INTER_AREA)


def apply_roi(frame: np.ndarray, camera_role: str) -> np.ndarray:
    cfg = ROI_CONFIG[camera_role]
    h, w = frame.shape[:2]
    y1 = int(h * cfg["y_start"])
    y2 = int(h * cfg["y_end"])
    x1 = int(w * cfg["x_start"])
    x2 = int(w * cfg["x_end"])
    return frame[y1:y2, x1:x2]


# =============================================================================
#  Automatska detekcija pokreta
# =============================================================================

def detect_motion_segments(
    video_path: str,
    camera_role: str,
    min_area: int = 2000,
    gap_sec: float = 2.0,
) -> list[tuple[float, float]]:
    """
    Automatski pronalazi vremenske segmente gdje ima pokreta u videu.

    Koristi MOG2 background subtractor — uci kako izgleda pozadina
    (prazan put) i detektuje sve sto se razlikuje od nje (vozila).

    Parametri:
        min_area:  minimalna povrsina pokreta u pikselima da se smatra vozilom
                   (manji broj = osjetljiviji, veci = ignorise sitne stvari)
        gap_sec:   koliko sekundi pauze između detekcija spajamo u jedan segment
                   (npr. vozilo koje stane na 1s ne prekida segment)

    Vraca:
        [(start_sec, end_sec), ...] — lista segmenata sa pokretom
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Ne mogu otvoriti video: {video_path}")

    fps        = cap.get(cv2.CAP_PROP_FPS) or 30.0
    gap_frames = int(gap_sec * fps)

    # MOG2 — adaptivni background subtractor
    # history=500: uci na osnovu zadnjih 500 frameova
    # varThreshold=40: osjetljivost (nizi = osjetljiviji na promjene)
    bg_sub = cv2.createBackgroundSubtractorMOG2(
        history=500,
        varThreshold=40,
        detectShadows=False,  # False = brze, sjene nas ne interesuju
    )

    segments       = []
    in_motion      = False
    motion_start   = 0
    last_motion    = 0
    frame_num      = 0

    print(f"  Skenujem video za pokret...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_num += 1

        # Preskoci svaki drugi frame za brze skeniranje
        if frame_num % 2 != 0:
            continue

        frame_small = resize_frame(frame, FRAME_RESIZE_WIDTH)
        roi_frame   = apply_roi(frame_small, camera_role)

        mask        = bg_sub.apply(roi_frame)
        motion_area = cv2.countNonZero(mask)

        if motion_area > min_area:
            if not in_motion:
                in_motion    = True
                motion_start = frame_num
                print(f"  Pokret detektovan u {frame_num/fps:.1f}s")
            last_motion = frame_num

        else:
            # Ako je proslo gap_frames bez pokreta — zatvori segment
            if in_motion and (frame_num - last_motion) > gap_frames:
                in_motion = False
                start_sec = motion_start / fps
                end_sec   = last_motion / fps

                # Ignoriši segmente krace od 1 sekunde (suma, lisce...)
                if (end_sec - start_sec) >= 1.0:
                    segments.append((start_sec, end_sec))
                    print(f"  Segment: {start_sec:.1f}s – {end_sec:.1f}s  ({end_sec-start_sec:.1f}s)")

    # Zatvori posljednji segment ako video zavrsava u pokretu
    if in_motion:
        start_sec = motion_start / fps
        end_sec   = frame_num / fps
        if (end_sec - start_sec) >= 1.0:
            segments.append((start_sec, end_sec))
            print(f"  Segment: {start_sec:.1f}s – {end_sec:.1f}s  ({end_sec-start_sec:.1f}s)")

    cap.release()
    print(f"  Pronadjeno {len(segments)} segmenata sa pokretom.")
    return segments


# =============================================================================
#  Segment obrada
# =============================================================================

def process_segment(
    cap: cv2.VideoCapture,
    fps: float,
    start_sec: float,
    end_sec: float,
    camera_role: str,
) -> dict | None:
    """
    Obradi jedan vremenski segment i vrati najbolji OCR kandidat.
    """
    start_frame = int(start_sec * fps)
    end_frame   = int(end_sec * fps)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    all_ocr_results  = []
    frames_processed = 0
    plates_found     = 0

    while True:
        current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if current_frame > end_frame:
            break

        ret, frame = cap.read()
        if not ret:
            break

        if current_frame % PROCESS_EVERY_N_FRAMES != 0:
            continue

        frames_processed += 1
        frame      = resize_frame(frame, FRAME_RESIZE_WIDTH)
        frame      = apply_roi(frame, camera_role)
        detections = detect_plates_in_frame(frame)

        for detection in detections:
            ocr_items = run_ocr(detection["plate_crop"])
            if ocr_items:
                plates_found += len(ocr_items)
                for item in ocr_items:
                    all_ocr_results.append({
                        "text":         item["text"],
                        "confidence":   item["confidence"],
                        "plate_crop":   detection["plate_crop"],
                        "vehicle_type": detection["vehicle_type"],
                    })

    print(f"  frames={frames_processed} | plates_pronadeno={plates_found} | ocr_skupljeno={len(all_ocr_results)}")

    return group_ocr_results(all_ocr_results)


# =============================================================================
#  Video obrada
# =============================================================================

def open_video(video_path: str) -> tuple[cv2.VideoCapture, float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Ne mogu otvoriti video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    return cap, fps

def merge_similar_results(results: list[dict]) -> list[dict]:
    """
    Spaja OCR varijacije istog auta.
    Primjer:
    A02J912 + 02J919 -> jedan rezultat
    K26E252 + K26E957 -> jedan rezultat
    """

    merged = []

    for item in results:
        matched = None

        for group in merged:
            time_gap = abs(item["first_seen_sec"] - group["last_seen_sec"])

            sim = similarity(item["text"], group["text"])

            same_tail = (
                len(item["text"]) >= 5
                and len(group["text"]) >= 5
                and item["text"][-4:] == group["text"][-4:]
            )

            overlap_time = (
                item["first_seen_sec"] <= group["last_seen_sec"] + 3
                and item["last_seen_sec"] >= group["first_seen_sec"] - 3
            )

            if overlap_time and (sim >= 0.55 or same_tail):
                matched = group
                break

        if matched is None:
            merged.append(item)
        else:
            # Zadrži bolji rezultat: veći confidence ili duži tekst
            if (
                item["confidence"] > matched["confidence"]
                or len(item["text"]) > len(matched["text"])
            ):
                matched["text"] = item["text"]
                matched["confidence"] = item["confidence"]
                matched["vehicle_type"] = item["vehicle_type"]
                matched["plate_crop"] = item["plate_crop"]

            matched["first_seen_sec"] = min(
                matched["first_seen_sec"],
                item["first_seen_sec"]
            )

            matched["last_seen_sec"] = max(
                matched["last_seen_sec"],
                item["last_seen_sec"]
            )

    return merged

def process_frame_stream(
    video_path: str,
    camera_role: str,
    max_frames: int | None = None,
) -> list[dict]:
    """
    Obrada jednog videa kao stream:
    - ne koristi rucne segmente
    - ne koristi bazu
    - skuplja OCR kroz vrijeme
    - vraca stabilne tablice
    """

    cap, fps = open_video(video_path)

    active_tracks = []
    final_results = []

    frame_num = 0

    print("Pokrecem frame stream obradu...")

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        frame_num += 1

        if max_frames is not None and frame_num > max_frames:
            break

        if frame_num % PROCESS_EVERY_N_FRAMES != 0:
            continue

        current_sec = frame_num / fps

        frame = resize_frame(frame, FRAME_RESIZE_WIDTH)
        frame = apply_roi(frame, camera_role)

        detections = detect_plates_in_frame(frame)

        frame_ocr_results = []

        for detection in detections:
            ocr_items = run_ocr(detection["plate_crop"])

            for item in ocr_items:
                frame_ocr_results.append({
                    "text": item["text"],
                    "confidence": item["confidence"],
                    "plate_crop": detection["plate_crop"],
                    "vehicle_type": detection["vehicle_type"],
                    "time_sec": current_sec
                })

        for item in frame_ocr_results:
            matched_track = None

            for track in active_tracks:
                if similarity(item["text"], track["representative"]) >= 0.78:
                    matched_track = track
                    break

            if matched_track is None:
                active_tracks.append({
                    "representative": item["text"],
                    "items": [item],
                    "first_seen_sec": current_sec,
                    "last_seen_sec": current_sec,
                    "last_update_frame": frame_num
                })
            else:
                matched_track["items"].append(item)
                matched_track["last_seen_sec"] = current_sec
                matched_track["last_update_frame"] = frame_num

                if item["confidence"] > max(i["confidence"] for i in matched_track["items"]):
                    matched_track["representative"] = item["text"]

        still_active = []

        for track in active_tracks:
            frames_since_seen = frame_num - track["last_update_frame"]
            seconds_since_seen = frames_since_seen / fps

            if seconds_since_seen > 2.0:
                best = group_ocr_results(track["items"])

                if best is not None and len(track["items"]) >= 2:
                    final_results.append({
                        "text": best["text"],
                        "confidence": best["confidence"],
                        "first_seen_sec": track["first_seen_sec"],
                        "last_seen_sec": track["last_seen_sec"],
                        "vehicle_type": best.get("vehicle_type", "vehicle"),
                        "plate_crop": best.get("plate_crop")
                    })

                    print(
                        f"STABLE PLATE: {best['text']} | "
                        f"votes={len(track['items'])} | "
                        f"time={track['first_seen_sec']:.1f}-{track['last_seen_sec']:.1f}s"
                    )
            else:
                still_active.append(track)

        active_tracks = still_active

    for track in active_tracks:
        best = group_ocr_results(track["items"])

        if best is not None and len(track["items"]) >= 2:
            final_results.append({
                "text": best["text"],
                "confidence": best["confidence"],
                "first_seen_sec": track["first_seen_sec"],
                "last_seen_sec": track["last_seen_sec"],
                "vehicle_type": best.get("vehicle_type", "vehicle"),
                "plate_crop": best.get("plate_crop")
            })

    cap.release()

    merged_results = merge_similar_results(final_results)

    print(f"Raw stable plates: {len(final_results)}")
    print(f"Merged stable plates: {len(merged_results)}")

    return merged_results 