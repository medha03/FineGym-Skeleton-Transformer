
import torch
from tqdm import tqdm


def evaluate_model(model, test_loader, criterion, device):
    model.eval()

    test_loss = 0.0

    top1_correct = 0
    top3_correct = 0
    top5_correct = 0

    test_total = 0

    with torch.no_grad():

        for pose, motion, labels in tqdm(
            test_loader,
            desc="Testing..."
        ):
            pose = pose.to(device, non_blocking=True)
            motion = motion.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                outputs = model(pose, motion)
                loss = criterion(outputs, labels)

            batch_size = labels.size(0)

            test_loss += loss.item() * batch_size

            # Top-1 accuracy
            _, top1_pred = outputs.topk(1, dim=1)

            top1_correct += (
                top1_pred.squeeze(1) == labels
            ).sum().item()

            # Top-3 accuracy
            _, top3_pred = outputs.topk(3, dim=1)

            top3_correct += (
                top3_pred == labels.unsqueeze(1)
            ).any(dim=1).sum().item()

            # Top-5 accuracy
            _, top5_pred = outputs.topk(5, dim=1)

            top5_correct += (
                top5_pred == labels.unsqueeze(1)
            ).any(dim=1).sum().item()

            test_total += batch_size

    avg_test_loss = test_loss / test_total

    top1_accuracy = (top1_correct / test_total) * 100
    top3_accuracy = (top3_correct / test_total) * 100
    top5_accuracy = (top5_correct / test_total) * 100

    print(f"\nTest Loss: {avg_test_loss:.4f}")
    print(f"Top-1 Accuracy: {top1_accuracy:.2f}%")
    print(f"Top-3 Accuracy: {top3_accuracy:.2f}%")
    print(f"Top-5 Accuracy: {top5_accuracy:.2f}%")

    return (
        avg_test_loss,
        top1_accuracy,
        top3_accuracy,
        top5_accuracy,
    )


def save_test_results(
    results,
    output_path,
):
    test_loss, test_top1, test_top3, test_top5 = results

    with open(output_path, "w") as f:
        f.write("FineGym Skeleton Transformer - Test Results\n")
        f.write("=" * 50 + "\n\n")

        f.write(f"Test Loss:      {test_loss:.4f}\n")
        f.write(f"Top-1 Accuracy: {test_top1:.2f}%\n")
        f.write(f"Top-3 Accuracy: {test_top3:.2f}%\n")
        f.write(f"Top-5 Accuracy: {test_top5:.2f}%\n")

    print(f"\nTest results saved to:\n{output_path}")
