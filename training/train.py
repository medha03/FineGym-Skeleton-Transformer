
import os
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .engine import run_epoch
from .checkpoint import save_checkpoint, load_checkpoint
from models.modules import conf_valid


@torch.no_grad()
def compute_channel_stats(batches):
    n, s, ss = 0, 0.0, 0.0

    for x, valid in batches:
        x = x.double()

        x = (
            x[valid]
            if valid is not None
            else x.reshape(-1, x.shape[-1])
        )

        n += x.shape[0]
        s = s + x.sum(0)
        ss = ss + (x * x).sum(0)

    mean = s / n
    std = (ss / n - mean ** 2).clamp(min=0).sqrt()

    return mean.float(), std.float()


def stats_iter(loader, which, conf_mode="channel", thr=0.1):
    for pose, motion, _ in loader:

        if conf_mode == "channel":
            valid_p = valid_m = None
        else:
            valid_p, valid_m = conf_valid(pose, thr)

        if which == "pose":
            x = pose if conf_mode == "channel" else pose[..., :2]
            yield x, valid_p
        else:
            yield motion, valid_m


def set_normalization_stats(model, train_loader, conf_mode="channel"):
    pose_mean, pose_std = compute_channel_stats(
        stats_iter(train_loader, "pose", conf_mode)
    )

    motion_mean, motion_std = compute_channel_stats(
        stats_iter(train_loader, "motion", conf_mode)
    )

    model.pose_embed.chan_norm.set_stats(
        pose_mean, pose_std
    )

    model.motion_embed.chan_norm.set_stats(
        motion_mean, motion_std
    )

    assert model.pose_embed.chan_norm.is_set.item()
    assert model.motion_embed.chan_norm.is_set.item()

    print("Pose and motion normalization statistics successfully set.")


def train_model(
    model,
    train_loader,
    val_loader,
    device,
    checkpoint_dir,
    epochs=100,
    patience=30,
    learning_rate=3e-4,
    weight_decay=0.05,
    label_smoothing=0.1,
    resume=True,
):
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_path = os.path.join(
        checkpoint_dir, "latest_checkpoint.pth"
    )

    best_model_path = os.path.join(
        checkpoint_dir, "best_model.pth"
    )

    history_path = os.path.join(
        checkpoint_dir, "train_history.npz"
    )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss(
        label_smoothing=label_smoothing
    )

    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=0,
    )

    # Initialize training history
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    learning_rates = []

    if resume and os.path.exists(history_path):
        history = np.load(history_path)

        train_losses = history["train_losses"].tolist()
        train_accs = history["train_accs"].tolist()
        val_losses = history["val_losses"].tolist()
        val_accs = history["val_accs"].tolist()
        learning_rates = history["learning_rates"].tolist()

        print(
            f"Loaded training history "
            f"({len(train_losses)} completed epochs)"
        )

    # Initialize training state
    start_epoch = 1
    best_val_acc = 0.0
    epochs_no_improve = 0

    if resume and os.path.exists(checkpoint_path):
        (
            start_epoch,
            best_val_acc,
            epochs_no_improve,
        ) = load_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            scheduler,
            device,
        )
    else:
        print("Starting training from scratch.")

    # Training loop
    for epoch in range(start_epoch, epochs + 1):

        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
        )

        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            criterion,
            device,
        )

        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        learning_rates.append(current_lr)

        # Save training history
        np.savez(
            history_path,
            epoch=np.arange(1, len(train_losses) + 1),
            train_losses=np.array(train_losses),
            train_accs=np.array(train_accs),
            val_losses=np.array(val_losses),
            val_accs=np.array(val_accs),
            learning_rates=np.array(learning_rates),
        )

        # Check for improvement
        improved = val_acc > best_val_acc

        if improved:
            best_val_acc = val_acc
            epochs_no_improve = 0

            torch.save(
                model.state_dict(),
                best_model_path,
            )
        else:
            epochs_no_improve += 1

        # Save complete checkpoint
        save_checkpoint(
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_val_acc=best_val_acc,
            epochs_no_improve=epochs_no_improve,
            path=checkpoint_path,
        )

        print(
            f"[{epoch:03d}/{epochs}] "
            f"train loss: {train_loss:.4f} "
            f"acc: {train_acc:.3f} | "
            f"val loss: {val_loss:.4f} "
            f"acc: {val_acc:.3f} | "
            f"lr: {current_lr:.6f}"
            + (" ✓" if improved else "")
        )

        if epochs_no_improve >= patience:
            print(f"Early stopping after {epoch} epochs")
            break

    return model
