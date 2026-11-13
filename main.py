
from pathlib import Path
import torch

from evaluation.evaluate import evaluate_model, save_test_results
from config import *
import torch.nn as nn
from data.dataset import FineGYMSkeletonDataset
from models.transformer import SkeletonSpatioTemporalTransformer
from training.train import train_model, set_normalization_stats
from utils.seed import set_seed, make_loader
from utils.device import get_device


def main():

    # Set random seed
    set_seed(SEED)

    # Select device
    device = get_device()

    # Dataset paths
    train_path = DATA_DIR / "train.pkl"
    val_path = DATA_DIR / "val.pkl"
    test_path = DATA_DIR / "test.pkl"

    for path in [train_path, val_path, test_path]:
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {path}"
            )

    # Load datasets
    train_dataset = FineGYMSkeletonDataset(train_path)
    val_dataset = FineGYMSkeletonDataset(val_path)
    test_dataset = FineGYMSkeletonDataset(test_path)

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # Create DataLoaders
    train_loader = make_loader(
        train_dataset, SEED, shuffle=True
    )

    val_loader = make_loader(
        val_dataset, SEED, shuffle=False
    )

    test_loader = make_loader(
        test_dataset, SEED, shuffle=False
    )

    # Initialize model
    model = SkeletonSpatioTemporalTransformer(
        num_joints=NUM_JOINTS,
        pose_channels=POSE_CHANNELS,
        motion_channels=MOTION_CHANNELS,
        d_model=D_MODEL,
        max_seq_len=MAX_SEQ_LEN,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        dim_feedforward=DIM_FEEDFORWARD,
        num_classes=NUM_CLASSES,
        pool=POOL,
        emb_dropout=EMB_DROPOUT,
        fusion_dropout=FUSION_DROPOUT,
        pe_dropout=PE_DROPOUT,
        transf_dropout=TRANSF_DROPOUT,
        flatten_dropout=FLATTEN_DROPOUT,
        conf_mode=CONF_MODE,
        num_spatial_layers=NUM_SPATIAL_LAYERS,
        joint_pool=JOINT_POOL,
    )

    # Compute normalization statistics from training data
    set_normalization_stats(
        model,
        train_loader,
        conf_mode=CONF_MODE,
    )

    # Train model
    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=CHECKPOINT_DIR,
        epochs=EPOCHS,
        patience=PATIENCE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        label_smoothing=LABEL_SMOOTHING,
        resume=RESUME,
    )

    # Load the best model checkpoint
    best_model_path = CHECKPOINT_DIR / "best_model.pth"

    if not best_model_path.exists():
        raise FileNotFoundError(
            f"Best model checkpoint not found: {best_model_path}"
        )

    model.load_state_dict(
        torch.load(best_model_path, map_location=device)
    )

    # Evaluate on the test set
    test_results = evaluate_model(
        model,
        test_loader,
        nn.CrossEntropyLoss(),
        device,
    )

    # Save test results
    save_test_results(
        test_results,
        CHECKPOINT_DIR / "test_results.txt",
    )


if __name__ == "__main__":
    main()
