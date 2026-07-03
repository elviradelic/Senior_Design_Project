from campus_traffic.pipeline.normalizer import (
    clean_plate,
    create_match_key,
    plate_similarity,
    is_partial_match,
    detect_country,
)


# =============================================================================
#  Blacklist
# =============================================================================

def check_blacklist(cursor, plate_text: str) -> dict:
    detected_clean = clean_plate(plate_text)
    detected_key = create_match_key(plate_text)

    cursor.execute(
        """
        SELECT plate_text, match_key, reason
        FROM blacklisted_vehicles
        """
    )

    for plate, stored_match_key, reason in cursor.fetchall():
        plate_clean = clean_plate(plate)
        plate_key = stored_match_key or create_match_key(plate)

        if detected_clean == plate_clean:
            return {
                "is_blacklisted": True,
                "plate": plate,
                "reason": reason
            }

        if detected_key == plate_key:
            return {
                "is_blacklisted": True,
                "plate": plate,
                "reason": reason
            }

        if plate_similarity(detected_key, plate_key) >= 0.90:
            return {
                "is_blacklisted": True,
                "plate": plate,
                "reason": reason
            }

    return {
        "is_blacklisted": False
    }


# =============================================================================
#  Authorization
# =============================================================================

def check_authorization(cursor, plate_text: str) -> dict:
    normalized = clean_plate(plate_text)
    match_key = create_match_key(plate_text)

    blacklist = check_blacklist(cursor, plate_text)

    if blacklist["is_blacklisted"]:
        return {
            "status": "BLACKLISTED",
            "decision": "BLOCK_ACCESS",
            "matched_plate": blacklist["plate"],
            "normalized": normalized,
            "match_key": match_key,
        }

    cursor.execute(
        """
        SELECT plate_text, normalized_plate_text, match_key
        FROM authorized_vehicles
        WHERE is_active = TRUE
        """
    )

    authorized = cursor.fetchall()

    for plate, normalized_plate, stored_match_key in authorized:
        authorized_clean = clean_plate(normalized_plate)
        authorized_key = stored_match_key or create_match_key(normalized_plate)

        if normalized == authorized_clean:
            return {
                "status": "AUTHORIZED",
                "decision": "ALLOW",
                "matched_plate": plate,
                "normalized": normalized,
                "match_key": match_key,
            }

        if match_key == authorized_key:
            return {
                "status": "AUTHORIZED",
                "decision": "ALLOW",
                "matched_plate": plate,
                "normalized": normalized,
                "match_key": match_key,
            }

    best_match = None
    best_score = 0.0

    for plate, normalized_plate, stored_match_key in authorized:
        authorized_key = stored_match_key or create_match_key(normalized_plate)
        score = plate_similarity(match_key, authorized_key)

        if score > best_score:
            best_score = score
            best_match = plate

    if best_match is not None and best_score >= 0.82:
        return {
            "status": "PARTIAL_AUTHORIZED",
            "decision": "ALLOW_WITH_WARNING",
            "matched_plate": best_match,
            "normalized": normalized,
            "match_key": match_key,
        }

    for plate, normalized_plate, stored_match_key in authorized:
        if is_partial_match(normalized, normalized_plate):
            return {
                "status": "PARTIAL_AUTHORIZED",
                "decision": "ALLOW_WITH_WARNING",
                "matched_plate": plate,
                "normalized": normalized,
                "match_key": match_key,
            }

    return {
        "status": "UNAUTHORIZED",
        "decision": "MANUAL_REVIEW",
        "matched_plate": None,
        "normalized": normalized,
        "match_key": match_key,
    }


# =============================================================================
#  Insert
# =============================================================================

def insert_detection(
    cursor,
    conn,
    plate_text: str,
    auth_result: dict,
    vehicle_type: str,
    confidence: float,
    camera_role: str,
    source: str,
    plate_image_path: str,
) -> int:

    country_info = detect_country(plate_text)

    cursor.execute(
        """
        INSERT INTO detections (
            raw_plate_text,
            normalized_plate_text,
            match_key,
            matched_plate_text,
            vehicle_type,
            country,
            country_code,
            country_confidence,
            confidence,
            access_status,
            access_decision,
            camera_role,
            source,
            plate_image_path
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING id
        """,
        (
            plate_text,
            auth_result["normalized"],
            auth_result["match_key"],
            auth_result["matched_plate"],
            vehicle_type,
            country_info["country"],
            country_info["country_code"],
            country_info["confidence"],
            float(confidence),
            auth_result["status"],
            auth_result["decision"],
            camera_role,
            source,
            plate_image_path,
        ),
    )

    detection_id = cursor.fetchone()[0]
    conn.commit()

    return detection_id