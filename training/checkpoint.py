
import random

import numpy as np
import torch


def save_checkpoint(
    epoch,
    model,
    optimizer,
    scheduler,
    best_val_acc,
    epochs_no_improve,
    path,
):
    checkpoint = {
        "epoch": epoch,

        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),

        "best_val_acc": best_val_acc,
        "epochs_no_improve": epochs_no_improve,

        # Random states for reproducibility
        "torch_rng_state": torch.get_rng_state(),

        "cuda_rng_state": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),

        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
    }

    torch.save(checkpoint, path)

    print(f"Checkpoint saved: epoch {epoch}")


def load_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    device,
):
    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    # Restore PyTorch CPU random state
    if "torch_rng_state" in checkpoint:
        torch_rng_state = (
            checkpoint["torch_rng_state"]
            .detach()
            .cpu()
            .to(torch.uint8)
        )

        torch.set_rng_state(torch_rng_state)

    # Restore CUDA random states
    if (
        checkpoint.get("cuda_rng_state") is not None
        and torch.cuda.is_available()
    ):
        cuda_rng_states = [
            state.detach().cpu().to(torch.uint8)
            for state in checkpoint["cuda_rng_state"]
        ]

        torch.cuda.set_rng_state_all(cuda_rng_states)

    # Restore NumPy random state
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(
            checkpoint["numpy_rng_state"]
        )

    # Restore Python random state
    if "python_rng_state" in checkpoint:
        random.setstate(
            checkpoint["python_rng_state"]
        )

    start_epoch = checkpoint["epoch"] + 1
    best_val_acc = checkpoint["best_val_acc"]
    epochs_no_improve = checkpoint["epochs_no_improve"]

    print(
        f"Resuming from epoch {start_epoch} "
        f"(last completed epoch: {checkpoint['epoch']})"
    )

    print(
        f"Best validation accuracy so far: {best_val_acc:.4f}"
    )

    return start_epoch, best_val_acc, epochs_no_improve
