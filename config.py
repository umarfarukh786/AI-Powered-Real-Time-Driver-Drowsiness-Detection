"""Central configuration for the Driver Drowsiness Detection System."""

from pathlib import Path

# Project paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent
SRC_DIR: Path = PROJECT_ROOT / "src"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DATA_DIR: Path = PROJECT_ROOT / "data"
SAMPLE_VIDEOS_DIR: Path = DATA_DIR / "sample_videos"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
DATABASE_DIR: Path = PROJECT_ROOT / "database"

# Default file paths
FACE_LANDMARKER_MODEL_PATH: Path = MODELS_DIR / "face_landmarker.task"
ALERT_SOUND_PATH: Path = ASSETS_DIR / "alert.wav"
LOGO_PATH: Path = ASSETS_DIR / "logo.png"
DB_PATH: Path = DATABASE_DIR / "drowsiness.db"

# Official MediaPipe Face Landmarker model URL (float16)
FACE_LANDMARKER_MODEL_URL: str = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Video capture settings
DEFAULT_CAMERA_INDEX: int = 0
CAMERA_WIDTH: int = 640
CAMERA_HEIGHT: int = 480
CAMERA_FPS: int = 30
CAMERA_PROBE_MAX_INDEX: int = 3
CAMERA_READ_TIMEOUT_RETRIES: int = 5

# Calibration settings
CALIBRATION_DURATION_SEC: float = 5.0
CALIBRATION_MIN_SAMPLES: int = 30
DEFAULT_BASELINE_EAR: float = 0.28
EAR_THRESHOLD_RATIO: float = 0.75  # Eye closed threshold = baseline_ear * ratio

# Eye / blink / PERCLOS thresholds (configurable software baselines)
EAR_CONSECUTIVE_CLOSED_SEC: float = 1.5
MIN_BLINK_DURATION_SEC: float = 0.06
MAX_BLINK_DURATION_SEC: float = 0.45
PERCLOS_WINDOW_SEC: float = 60.0
PERCLOS_WARNING_PCT: float = 15.0
PERCLOS_DROWSY_PCT: float = 25.0

# Yawning (MAR) thresholds
MAR_THRESHOLD: float = 0.60
YAWN_MIN_DURATION_SEC: float = 1.2
YAWN_COOLDOWN_SEC: float = 2.5

# Head pose thresholds (degrees)
HEAD_PITCH_DOWN_DEG: float = 15.0
HEAD_NOD_MIN_DURATION_SEC: float = 1.2

# Drowsiness Risk Engine categories (0-100)
RISK_NORMAL_MAX: int = 24
RISK_WARNING_MAX: int = 49
RISK_DROWSY_MAX: int = 74
RISK_CRITICAL_MAX: int = 100

# Alert settings
DEFAULT_ALERT_VOLUME: float = 0.75
DEFAULT_ALERT_COOLDOWN_SEC: float = 5.0
