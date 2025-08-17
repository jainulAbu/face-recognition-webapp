# Configuration file for AI Face Recognition System

# Face Recognition Settings
FACE_RECOGNITION_TOLERANCE = 0.6  # Lower = more strict, Higher = more lenient
FACE_DETECTION_MODEL = "hog"  # "hog" (faster) or "cnn" (more accurate)

# Video Processing Settings
FRAME_SKIP_RATIO = 1  # Process every Nth frame (1 = every frame, 2 = every other frame)
FRAME_RESIZE_FACTOR = 0.25  # Resize factor for processing (0.25 = 1/4 size)
WEBCAM_INDEX = 0  # Webcam device index (usually 0 for built-in webcam)

# Web Application Settings
FLASK_HOST = "0.0.0.0"  # Host to bind to
FLASK_PORT = 5000  # Port to run on
FLASK_DEBUG = True  # Debug mode (set to False in production)

# File Storage Settings
KNOWN_FACES_DIR = "known_faces"  # Directory to store known face images
UPLOADS_DIR = "static/uploads"  # Directory for temporary uploads
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}  # Allowed image formats

# Performance Settings
MAX_FACE_SIZE = 1024  # Maximum face image size in pixels
MIN_FACE_SIZE = 64  # Minimum face image size in pixels
MAX_FACES_PER_IMAGE = 10  # Maximum number of faces to process per image

# UI Settings
REFRESH_INTERVAL = 5000  # Refresh interval for known faces list (ms)
ALERT_DISPLAY_TIME = 5000  # How long to show alerts (ms)

# Security Settings
MAX_FILE_SIZE = 10 * 1024 * 1024  # Maximum file size (10MB)
ENABLE_FILE_VALIDATION = True  # Enable file type and size validation
