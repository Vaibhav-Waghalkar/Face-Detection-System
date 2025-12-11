"""
Configuration for face recognition project.

Notes:
- Legacy constants remain for backward compatibility with CLI scripts.
- New Config class adds UI/camera/notification settings with load/save helpers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

# --------------------------------------------------------------------------- #
# Legacy configuration (kept intact to avoid breaking existing scripts)       #
# --------------------------------------------------------------------------- #
# Fill these with your Telegram bot credentials
# You can also set them via environment variables TELEGRAM_BOT_TOKEN and TELEGRAM_ADMIN_CHAT_ID
TELEGRAM_BOT_TOKEN = "8164979830:AAGMPFSvc-yGPfUTxIfFG2AV_70IlrQ9yCk"
TELEGRAM_ADMIN_CHAT_ID = "7361910235"  # e.g., 123456789

# Strictness toggle for recognition thresholds
STRICT_MODE = True

# Base thresholds (more lenient)
BASE_UNKNOWN_THRESHOLD = 0.92
BASE_MARGIN_MIN = 0.30
BASE_ABS_MIN_PROB = 0.70

# Strict thresholds (default)
STRICT_UNKNOWN_THRESHOLD = 0.92
STRICT_MARGIN_MIN = 0.30
STRICT_ABS_MIN_PROB = 0.70

# Export effective thresholds based on STRICT_MODE
if STRICT_MODE:
    UNKNOWN_THRESHOLD = STRICT_UNKNOWN_THRESHOLD
    MARGIN_MIN = STRICT_MARGIN_MIN
    ABS_MIN_PROB = STRICT_ABS_MIN_PROB
else:
    UNKNOWN_THRESHOLD = BASE_UNKNOWN_THRESHOLD
    MARGIN_MIN = BASE_MARGIN_MIN
    ABS_MIN_PROB = BASE_ABS_MIN_PROB

# Minimum seconds between two alerts to avoid spamming
ALERT_COOLDOWN_SECONDS = 15

# Length of the clip to record when an unknown is detected
UNKNOWN_CLIP_SECONDS = 5

# Output directory for saved clips
UNKNOWN_CLIPS_DIR = "output/unknown_clips"

# Camera target FPS (attempted; actual may depend on hardware/driver)
CAMERA_TARGET_FPS = 60

# Recording FPS for saved clips
CLIP_FPS = 60

# Resize width for processing (smaller is faster). Typical values: 480, 600, 720
FRAME_WIDTH = 640

# Only run embedding/classification every N frames (>=1). 2 or 3 speeds up a lot.
PROCESS_EVERY_N = 2

# Minimum confidence for face detector (0..1). Lower to 0.3 if faces are not detected.
FACE_DET_CONFIDENCE = 0.5

# Optional: Enhance face ROI before embedding to improve recognition on low-light/soft images
ENHANCE_FACE = True
# CLAHE controls
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
# Unsharp mask controls
UNSHARP_AMOUNT = 1.0  # 0=off, 1=moderate, 1.5=strong
UNSHARP_KERNEL = (0, 0)  # (0,0) lets GaussianBlur decide from sigma
UNSHARP_SIGMA = 1.0
# Expand detected bounding box by this fraction to include more context (e.g., 0.10 = 10%)
BBOX_EXPAND_RATIO = 0.10

# --------------------------------------------------------------------------- #
# New structured configuration for UI-centric features                        #
# --------------------------------------------------------------------------- #

DEFAULT_CONFIG_PATH = Path("config.json")


class Config:
    # Camera settings
    DEFAULT_CAMERA = 0
    DROIDCAM_IP = ""
    RESOLUTION = (640, 480)
    FPS_LIMIT = 30

    # Detection settings
    CONFIDENCE_THRESHOLD = 0.6
    MIN_FACE_SIZE = 30
    DETECTION_INTERVAL = 1  # frames

    # Telegram settings
    TELEGRAM_BOT_TOKEN = TELEGRAM_BOT_TOKEN
    TELEGRAM_CHAT_ID = TELEGRAM_ADMIN_CHAT_ID
    NOTIFICATION_COOLDOWN = 300
    ENABLE_NOTIFICATIONS = True

    # UI settings
    THEME = "dark"
    WINDOW_SIZE = (1200, 700)

    # Paths
    DATASET_PATH = "dataset/"
    OUTPUT_PATH = "output/"
    MODEL_PATH = "output/recognizer.pickle"

    @classmethod
    def as_dict(cls) -> Dict[str, Any]:
        return {
            "DEFAULT_CAMERA": cls.DEFAULT_CAMERA,
            "DROIDCAM_IP": cls.DROIDCAM_IP,
            "RESOLUTION": list(cls.RESOLUTION),
            "FPS_LIMIT": cls.FPS_LIMIT,
            "CONFIDENCE_THRESHOLD": cls.CONFIDENCE_THRESHOLD,
            "MIN_FACE_SIZE": cls.MIN_FACE_SIZE,
            "DETECTION_INTERVAL": cls.DETECTION_INTERVAL,
            "TELEGRAM_BOT_TOKEN": cls.TELEGRAM_BOT_TOKEN,
            "TELEGRAM_CHAT_ID": cls.TELEGRAM_CHAT_ID,
            "NOTIFICATION_COOLDOWN": cls.NOTIFICATION_COOLDOWN,
            "ENABLE_NOTIFICATIONS": cls.ENABLE_NOTIFICATIONS,
            "THEME": cls.THEME,
            "WINDOW_SIZE": list(cls.WINDOW_SIZE),
            "DATASET_PATH": cls.DATASET_PATH,
            "OUTPUT_PATH": cls.OUTPUT_PATH,
            "MODEL_PATH": cls.MODEL_PATH,
        }

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        """Load settings from JSON file; silently ignore if missing."""
        cfg_path = Path(path)
        if not cfg_path.exists():
            return
        try:
            data = json.loads(cfg_path.read_text())
        except Exception:
            return

        def _get(key: str, default: Any) -> Any:
            return data.get(key, default)

        cls.DEFAULT_CAMERA = _get("DEFAULT_CAMERA", cls.DEFAULT_CAMERA)
        cls.DROIDCAM_IP = _get("DROIDCAM_IP", cls.DROIDCAM_IP)
        cls.RESOLUTION = tuple(_get("RESOLUTION", list(cls.RESOLUTION)))
        cls.FPS_LIMIT = _get("FPS_LIMIT", cls.FPS_LIMIT)
        cls.CONFIDENCE_THRESHOLD = _get("CONFIDENCE_THRESHOLD", cls.CONFIDENCE_THRESHOLD)
        cls.MIN_FACE_SIZE = _get("MIN_FACE_SIZE", cls.MIN_FACE_SIZE)
        cls.DETECTION_INTERVAL = _get("DETECTION_INTERVAL", cls.DETECTION_INTERVAL)
        cls.TELEGRAM_BOT_TOKEN = _get("TELEGRAM_BOT_TOKEN", cls.TELEGRAM_BOT_TOKEN)
        cls.TELEGRAM_CHAT_ID = _get("TELEGRAM_CHAT_ID", cls.TELEGRAM_CHAT_ID)
        cls.NOTIFICATION_COOLDOWN = _get("NOTIFICATION_COOLDOWN", cls.NOTIFICATION_COOLDOWN)
        cls.ENABLE_NOTIFICATIONS = _get("ENABLE_NOTIFICATIONS", cls.ENABLE_NOTIFICATIONS)
        cls.THEME = _get("THEME", cls.THEME)
        cls.WINDOW_SIZE = tuple(_get("WINDOW_SIZE", list(cls.WINDOW_SIZE)))
        cls.DATASET_PATH = _get("DATASET_PATH", cls.DATASET_PATH)
        cls.OUTPUT_PATH = _get("OUTPUT_PATH", cls.OUTPUT_PATH)
        cls.MODEL_PATH = _get("MODEL_PATH", cls.MODEL_PATH)

    @classmethod
    def save(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> None:
        """Persist settings to JSON file."""
        cfg_path = Path(path)
        cfg_path.write_text(json.dumps(cls.as_dict(), indent=2))


# Backward compatibility: expose new values for newer modules while keeping legacy names
UI_CONFIDENCE_THRESHOLD = Config.CONFIDENCE_THRESHOLD
UI_MIN_FACE_SIZE = Config.MIN_FACE_SIZE
UI_DETECTION_INTERVAL = Config.DETECTION_INTERVAL
