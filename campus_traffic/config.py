# =============================================================================
#  config.py — single video ANPR test mode
# =============================================================================

DB_CONFIG = {
    
}

# Jedan video za stabilizaciju sistema
VIDEO_SOURCE = "exit_short.mp4"
CAMERA_ROLE = "EXIT"

#DUAL Stream logika
ENTRY_SOURCE = "camera_entry.mp4"
EXIT_SOURCE = "camera_exit.mp4"
EXIT_START_DELAY_SECONDS = 120
EXIT_MATCH_SCORE = 0.78

# Obrada videa
PROCESS_EVERY_N_FRAMES = 8
FRAME_RESIZE_WIDTH = 840
MAX_FRAMES = None

DISPLAY_WINDOWS = True

# ROI za traffic.mp4
# Ako tablica nije u ovom dijelu slike, kasnije ćemo pomjeriti ove vrijednosti.
ROI_CONFIG = {
    "ENTRY": {
        "y_start": 0.25,
        "y_end": 0.95,
        "x_start": 0.00,
        "x_end": 1.00,
    },
    "EXIT": {
        "y_start": 0.25,
        "y_end": 0.95,
        "x_start": 0.00,
        "x_end": 1.00,
    },
}

# Modeli
PLATE_MODEL_PATH = "best.pt"

# OCR
OCR_GPU = False
OCR_CONFIDENCE_MIN = 0.40

# YOLO plate detection
PLATE_MODEL_CONFIDENCE = 0.18

# OCR voting
MIN_GROUP_SCORE = 0.78

# Duplicate suppression
SAVE_COOLDOWN_SECONDS = 5
SIMILARITY_DUPLICATE_SCORE = 0.85