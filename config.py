# config.py

CSV_PATH = "processed_data/metadata/final_metadata.csv"
IMAGE_PATH = "processed_data/slices"

SAMPLE_SIZE = 10000
BATCH_SIZE = 2
IMG_SIZE = 224

NUM_CLASSES = 3
LABELS = ["CN", "MCI", "AD"]

EPOCHS = 10
LR = 1e-4

EARLY_STOP = 3
SAVE_DIR = "outputs"