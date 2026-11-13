
from pathlib import Path


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

# Update this path to the location of your FineGym
# skeleton dataset on your computer.
DATA_DIR = PROJECT_ROOT / "data" # !! CHANGE !!

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


# --------------------------------------------------
# Dataset configuration
# --------------------------------------------------

NUM_JOINTS = 17
POSE_CHANNELS = 3
MOTION_CHANNELS = 2
NUM_CLASSES = 99

MAX_SEQ_LEN = 64


# --------------------------------------------------
# Model configuration
# --------------------------------------------------

D_MODEL = 256
NUM_LAYERS = 6
NUM_HEADS = 8
DIM_FEEDFORWARD = 512

POOL = "mean"

EMB_DROPOUT = 0.1
FUSION_DROPOUT = 0.1
PE_DROPOUT = 0.1
TRANSF_DROPOUT = 0.2
FLATTEN_DROPOUT = 0.0

CONF_MODE = "channel"

NUM_SPATIAL_LAYERS = 2
JOINT_POOL = "flatten"


# --------------------------------------------------
# DataLoader configuration
# --------------------------------------------------

BATCH_SIZE = 32
NUM_WORKERS = 8
PIN_MEMORY = True
PREFETCH_FACTOR = 2
PERSISTENT_WORKERS = True

SEED = 45


# --------------------------------------------------
# Training configuration
# --------------------------------------------------

EPOCHS = 100
PATIENCE = 30

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1

GRAD_CLIP_NORM = 1.0

RESUME = True
