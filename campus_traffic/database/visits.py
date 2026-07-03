
from campus_traffic.config import EXIT_MATCH_SCORE
from campus_traffic.pipeline.normalizer import similarity


def update_campus_visit(
    cursor, conn,
    normalized_plate_text: str,
    camera_role: str,
    detection_id: int,
) -> None:

    if camera_role == "ENTRY":
        cursor.execute(
            """
            SELECT id FROM campus_visits
            WHERE normalized_plate_text = %s AND status = 'ON_CAMPUS'
            LIMIT 1
            """,
            (normalized_plate_text,),
        )
        if cursor.fetchone() is None:
            cursor.execute(
                """
                INSERT INTO campus_visits
                    (normalized_plate_text, entry_time, entry_detection_id, status)
                VALUES (%s, CURRENT_TIMESTAMP, %s, 'ON_CAMPUS')
                """,
                (normalized_plate_text, detection_id),
            )
            conn.commit()
            print(f"[VISIT] Entry recorded: {normalized_plate_text}")

    elif camera_role == "EXIT":
        cursor.execute(
            """
            SELECT id, entry_time, normalized_plate_text
            FROM campus_visits
            WHERE status = 'ON_CAMPUS'
            """
        )
        visits = cursor.fetchall()

        best_visit, best_score = None, 0.0
        for visit in visits:
            _, _, entry_plate = visit
            score = similarity(normalized_plate_text, entry_plate)
            length_diff = abs(len(normalized_plate_text) - len(entry_plate))
            if score > best_score and length_diff <= 1:
                best_score = score
                best_visit = visit

        if best_visit and best_score >= EXIT_MATCH_SCORE:
            visit_id, _, matched_plate = best_visit
            cursor.execute(
                """
                UPDATE campus_visits
                SET
                    exit_time          = CURRENT_TIMESTAMP,
                    exit_detection_id  = %s,
                    duration_minutes   = EXTRACT(EPOCH FROM (CURRENT_TIMESTAMP - entry_time)) / 60,
                    status             = 'COMPLETED'
                WHERE id = %s
                """,
                (detection_id, visit_id),
            )
            conn.commit()
            print(
                f"[VISIT] Exit recorded: {normalized_plate_text} "
                f"| matched entry: {matched_plate} | score={best_score:.2f}"
            )
        else:
            print(f"[VISIT] No reliable entry match for exit: {normalized_plate_text}")
