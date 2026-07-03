import re
from difflib import SequenceMatcher


def clean_plate(text: str) -> str:
    if text is None:
        return ""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def create_match_key(text: str) -> str:
    """
    Samo za poređenje. Ne koristi se kao prikaz tablice.
    """
    text = clean_plate(text)

    mapping = {
        "O": "0",
        "Q": "0",
        "D": "0",
        "I": "1",
        "L": "1",
        "T": "1",
        "Z": "7",
        "S": "5",
        "B": "8",
        "G": "4",
        "9": "2",
    }

    return "".join(mapping.get(char, char) for char in text)


def plate_similarity(a: str, b: str) -> float:
    clean_a = clean_plate(a)
    clean_b = clean_plate(b)

    key_a = create_match_key(a)
    key_b = create_match_key(b)

    raw_score = SequenceMatcher(None, clean_a, clean_b).ratio()
    key_score = SequenceMatcher(None, key_a, key_b).ratio()

    return max(raw_score, key_score)


def is_partial_match(detected_plate: str, authorized_plate: str) -> bool:
    detected_key = create_match_key(detected_plate)
    authorized_key = create_match_key(authorized_plate)

    if detected_key == authorized_key:
        return False

    if abs(len(detected_key) - len(authorized_key)) > 1:
        return False

    if plate_similarity(detected_key, authorized_key) >= 0.78:
        return True

    if len(detected_key) == len(authorized_key) + 1:
        return detected_key[:-1] == authorized_key

    if len(detected_key) + 1 == len(authorized_key):
        return authorized_key[:-1] == detected_key

    return False


def normalize_plate_for_storage(text: str) -> str:
    """
    Za bazu: samo očišćen OCR tekst.
    Bez agresivnog prepravljanja.
    """
    return clean_plate(text)


def detect_country(plate_text: str) -> dict:
    plate = clean_plate(plate_text)

    # Netherlands first, da 2GGB583 ne ode pogrešno u BIH
    if re.match(r"^[0-9][A-Z]{3}[0-9]{3}$", plate):
        return {"country": "Netherlands", "country_code": "NL", "confidence": "MEDIUM"}

    # BiH: OCR često pročita prvo slovo O kao broj 0
    if len(plate) == 7 and plate[0] == "0":
        bih_candidate = "O" + plate[1:]

        if re.match(r"^[A-Z][0-9]{2}[A-Z0-9][0-9]{3}$", bih_candidate):
            return {"country": "Bosnia and Herzegovina", "country_code": "BIH", "confidence": "MEDIUM"}

    # BiH standard
    if re.match(r"^[A-Z][0-9]{2}[A-Z0-9][0-9]{3}$", plate):
        return {"country": "Bosnia and Herzegovina", "country_code": "BIH", "confidence": "HIGH"}

    # BiH taxi/special
    if re.match(r"^TA[0-9]{5,6}$", plate):
        return {"country": "Bosnia and Herzegovina", "country_code": "BIH", "confidence": "MEDIUM"}

    if plate.startswith(("ZG", "ST", "RI", "OS", "DU", "PU", "KA", "ZD", "VK", "VT")):
        return {"country": "Croatia", "country_code": "HR", "confidence": "MEDIUM"}

    if plate.startswith(("BG", "NS", "NI", "KG", "SU", "CA", "PA", "ZR", "LE", "VA", "SA", "SM", "RU")):
        return {"country": "Serbia", "country_code": "SRB", "confidence": "MEDIUM"}

    if re.match(r"^(0[1-9]|[1-7][0-9]|8[0-1])[A-Z]{1,3}[0-9]{2,4}$", plate):
        return {"country": "Turkey", "country_code": "TR", "confidence": "MEDIUM"}

    if re.match(r"^[A-Z]{3}[0-9]{1,4}$", plate):
        return {"country": "Saudi Arabia", "country_code": "SA", "confidence": "LOW"}

    if re.match(r"^[A-Z][0-9]{4,5}$", plate):
        return {"country": "United Arab Emirates / Dubai", "country_code": "UAE", "confidence": "LOW"}

    return {"country": "Unknown", "country_code": "UNK", "confidence": "LOW"}

# Backward compatibility za visits.py i staru stabilnu logiku
similarity = plate_similarity