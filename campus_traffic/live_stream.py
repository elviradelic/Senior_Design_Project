import os
import time
import cv2

from campus_traffic.config import VIDEO_SOURCE, CAMERA_ROLE
from campus_traffic.video.processor import resize_frame, apply_roi
from campus_traffic.pipeline.detector import detect_plates_in_frame
from campus_traffic.pipeline.ocr import run_ocr, group_ocr_results, similarity
from campus_traffic.database.connection import get_connection
from campus_traffic.database.detections import check_authorization, insert_detection
from campus_traffic.database.visits import update_campus_visit

os.makedirs("plate_images", exist_ok=True)

PROCESS_EVERY_N_FRAMES = 5
TRACK_TIMEOUT_SECONDS = 0.8
MIN_VOTES_FOR_STABLE = 4

DUPLICATE_WINDOW_SECONDS = 8
DUPLICATE_SIMILARITY = 0.70


def is_duplicate(plate_text, current_sec, saved_recently):
    for saved in saved_recently:
        saved_plate = saved["plate"]
        saved_time = saved["time"]

        if current_sec - saved_time <= DUPLICATE_WINDOW_SECONDS:
            if similarity(plate_text, saved_plate) >= DUPLICATE_SIMILARITY:
                return True

    return False


def save_detection_to_database(cursor, conn, stable_plate, camera_role, source):
    plate_text = stable_plate["text"]
    auth_result = check_authorization(cursor, plate_text)

    timestamp = int(time.time())

    image_path = os.path.join(
        "plate_images",
        f"{camera_role}_{plate_text}_{timestamp}.jpg"
    )

    cv2.imwrite(image_path, stable_plate["plate_crop"])

    detection_id = insert_detection(
        cursor=cursor,
        conn=conn,
        plate_text=plate_text,
        auth_result=auth_result,
        vehicle_type=stable_plate.get("vehicle_type", "vehicle"),
        confidence=stable_plate["confidence"],
        camera_role=camera_role,
        source=source,
        plate_image_path=image_path,
    )
    update_campus_visit(
    cursor,
    conn,
    auth_result["normalized"],
    camera_role,
    detection_id
    )

    print(
        f"[LIVE] {plate_text} | "
        f"conf={stable_plate.get('confidence', 0):.2f} | "
        f"votes={stable_plate.get('vote_count', '?')} | "
        f"status={auth_result['status']} | "
        f"decision={auth_result['decision']} | "
        f"matched={auth_result['matched_plate']} | "
        f"id={detection_id}"
    )


def run_live_video_stream(video_path: str, camera_role: str):
    conn = get_connection()
    cursor = conn.cursor()

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Ne mogu otvoriti video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    frame_delay = 1.0 / fps
    frame_num = 0

    active_tracks = []
    saved_recently = []

    print("=" * 60)
    print("LIVE VIDEO SIMULATION MODE")
    print(f"Video source: {video_path}")
    print(f"Camera role:  {camera_role}")
    print(f"FPS:          {fps:.2f}")
    print("=" * 60)

    while True:
        loop_start = time.time()

        ret, frame = cap.read()

        if not ret:
            print("Kraj video streama.")
            break

        frame_num += 1
        current_sec = frame_num / fps

        if frame_num % PROCESS_EVERY_N_FRAMES != 0:
            time.sleep(max(0, frame_delay - (time.time() - loop_start)))
            continue

        frame = resize_frame(frame, 840)
        roi_frame = apply_roi(frame, camera_role)

        detections = detect_plates_in_frame(roi_frame)

        current_results = []

        for detection in detections:
            ocr_items = run_ocr(detection["plate_crop"])

            for item in ocr_items:
                current_results.append({
                    "text": item["text"],
                    "confidence": item["confidence"],
                    "plate_crop": detection["plate_crop"],
                    "vehicle_type": detection["vehicle_type"],
                    "time_sec": current_sec,
                })

        for item in current_results:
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
                    "last_update_sec": current_sec,
                })
            else:
                matched_track["items"].append(item)
                matched_track["last_seen_sec"] = current_sec
                matched_track["last_update_sec"] = current_sec

                if item["confidence"] > max(i["confidence"] for i in matched_track["items"]):
                    matched_track["representative"] = item["text"]

        still_active = []

        for track in active_tracks:
            seconds_since_seen = current_sec - track["last_update_sec"]

            if seconds_since_seen > TRACK_TIMEOUT_SECONDS:
                stable_plate = group_ocr_results(track["items"])

                if stable_plate["avg_confidence"] < 0.65:
                   continue

                if stable_plate is not None and len(track["items"]) >= MIN_VOTES_FOR_STABLE:
                    plate_text = stable_plate["text"]

                    if not is_duplicate(plate_text, current_sec, saved_recently):
                        stable_plate["plate_crop"] = stable_plate.get(
                            "plate_crop",
                            track["items"][-1]["plate_crop"]
                        )

                        stable_plate["vehicle_type"] = stable_plate.get(
                            "vehicle_type",
                            track["items"][-1]["vehicle_type"]
                        )

                        save_detection_to_database(
                            cursor,
                            conn,
                            stable_plate,
                            camera_role,
                            video_path
                        )

                        saved_recently.append({
                            "plate": plate_text,
                            "time": current_sec
                        })
            else:
                still_active.append(track)

        active_tracks = still_active

        cv2.imshow("Live Camera Simulation", roi_frame)

        for detection in detections:
           cv2.imshow(
              f"Plate Crop {camera_role}",
              detection["plate_crop"]
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Prekid korisnika.")
            break

        elapsed = time.time() - loop_start
        time.sleep(max(0, frame_delay - elapsed))

    cap.release()
    cursor.close()
    conn.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_live_video_stream(VIDEO_SOURCE, CAMERA_ROLE)