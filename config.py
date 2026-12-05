from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
STORAGE_PATH = ROOT / "data" / "embeddings.npz"
DETECTOR_SIZE = 640
CNN_SIZE = 299
EMBEDDING_SIZE = 2048
CAT_CLASS = 15
OTHER = "outra"
METRICS = ("cosine", "euclidean", "manhattan", "minkowski", "hamming")
DEFAULT_COSINE_MAX_DISTANCE = 0.24
