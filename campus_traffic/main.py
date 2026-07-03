"""
main.py — single video ANPR database mode

Cilj:
- obraditi jedan video
- detektovati stabilne tablice
- provjeriti authorization status
- upisati rezultate u bazu
"""

import os
import time
import cv2

from campus_traffic.config import VIDEO_SOURCE, CAMERA_ROLE, MAX_FRAMES
from campus_traffic.video.processor import process_frame_stream
from campus_traffic.database.connection import get_connection
from campus_traffic.database.detections import check_authorization, insert_detection

os.makedirs("plate_images", exist_ok=True)


def main():
    print("=" * 60)
    print("SINGLE VIDEO ANPR DATABASE MODE")
    print(f"Video:  {VIDEO_SOURCE}")
    print(f"Camera: {CAMERA_ROLE}")
    print("=" * 60)

    start_time = time.time()

    results = process_frame_stream(
        video_path=VIDEO_SOURCE,
        camera_role=CAMERA_ROLE,
        max_frames=MAX_FRAMES
    )

    conn = get_connection()
    cursor = conn.cursor()

    inserted_count = 0

    print("\n" + "=" * 60)
    print("FINAL RESULTS + DATABASE INSERT")
    print("=" * 60)

    if not results:
        print("No stable plates detected.")
    else:
        for index, item in enumerate(results, start=1):
            plate_text = item["text"]
            confidence = item["confidence"]

            auth_result = check_authorization(cursor, plate_text)

            image_path = None

            if item.get("plate_crop") is not None:
                timestamp = int(time.time())
                image_path = os.path.join(
                    "plate_images",
                    f"{CAMERA_ROLE}_{plate_text}_{timestamp}_{index}.jpg"
                )

                cv2.imwrite(image_path, item["plate_crop"])

            detection_id = insert_detection(
                cursor=cursor,
                conn=conn,
                plate_text=plate_text,
                auth_result=auth_result,
                vehicle_type=item.get("vehicle_type", "vehicle"),
                confidence=confidence,
                camera_role=CAMERA_ROLE,
                source=VIDEO_SOURCE,
                plate_image_path=image_path,
            )

            inserted_count += 1

            print(
                f"{index}. Plate: {plate_text} | "
                f"conf={confidence:.2f} | "
                f"status={auth_result['status']} | "
                f"decision={auth_result['decision']} | "
                f"matched={auth_result['matched_plate']} | "
                f"detection_id={detection_id}"
            )

    cursor.close()
    conn.close()

    end_time = time.time()

    print("=" * 60)
    print(f"Total stable plates: {len(results)}")
    print(f"Inserted detections: {inserted_count}")
    print(f"Processing time: {end_time - start_time:.2f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()