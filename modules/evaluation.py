import torch


CLASS_NAMES = {
    0: "Background",
    1: "Corrosion",
    2: "Crack",
    3: "Coating Damage",
}


def metrics_from_confusion_matrix(confusion_matrix, num_classes=4):
    """Compute per-class and aggregate segmentation metrics from a confusion matrix."""
    total_pixels = int(confusion_matrix.sum().item())
    total_correct = int(torch.trace(confusion_matrix).item())

    accuracy = total_correct / total_pixels if total_pixels > 0 else 0.0

    results = {
        "accuracy": accuracy,
        "total_pixels": total_pixels,
    }

    defect_precisions = []
    defect_recalls = []
    defect_f1s = []
    defect_dices = []
    defect_ious = []

    for class_id in range(num_classes):
        tp = int(confusion_matrix[class_id, class_id].item())
        fp = int(confusion_matrix[:, class_id].sum().item()) - tp
        fn = int(confusion_matrix[class_id, :].sum().item()) - tp
        support = tp + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        dice = f1
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

        name = CLASS_NAMES.get(class_id, f"Class {class_id}")
        results[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "dice": dice,
            "iou": iou,
            "support_pixels": support,
            "predicted_pixels": tp + fp,
        }

        if class_id > 0:
            defect_precisions.append(precision)
            defect_recalls.append(recall)
            defect_f1s.append(f1)
            defect_dices.append(dice)
            defect_ious.append(iou)

    results["macro_defect_avg"] = {
        "precision": sum(defect_precisions) / len(defect_precisions) if defect_precisions else 0.0,
        "recall": sum(defect_recalls) / len(defect_recalls) if defect_recalls else 0.0,
        "f1": sum(defect_f1s) / len(defect_f1s) if defect_f1s else 0.0,
        "dice": sum(defect_dices) / len(defect_dices) if defect_dices else 0.0,
        "iou": sum(defect_ious) / len(defect_ious) if defect_ious else 0.0,
    }

    return results


def calculate_metrics(predictions, targets, num_classes=4):
    """Calculate pixel accuracy and per-class Precision, Recall, F1, Dice, IoU."""
    predictions = predictions.reshape(-1).long()
    targets = targets.reshape(-1).long()

    valid_mask = (targets >= 0) & (targets < num_classes) & (predictions >= 0) & (predictions < num_classes)
    predictions = predictions[valid_mask]
    targets = targets[valid_mask]

    indices = targets * num_classes + predictions
    cm = torch.bincount(indices, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    return metrics_from_confusion_matrix(cm, num_classes=num_classes)


def evaluate_model_on_loader(model, data_loader, device="cpu", num_classes=4):
    """Evaluate a segmentation model across an entire DataLoader without storing all masks."""
    model.eval()
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    with torch.no_grad():
        for images, masks in data_loader:
            images = images.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1).cpu().reshape(-1)
            targets = masks.cpu().reshape(-1)
            indices = targets * num_classes + preds
            cm += torch.bincount(indices, minlength=num_classes * num_classes).reshape(num_classes, num_classes)

    return metrics_from_confusion_matrix(cm, num_classes=num_classes)


# ==========================================
# QUICK TEST
# ==========================================

if __name__ == "__main__":
    predictions = torch.tensor([
        [0, 1, 1, 2],
        [0, 1, 2, 2],
        [0, 0, 3, 3],
        [0, 0, 3, 3]
    ])

    targets = torch.tensor([
        [0, 1, 1, 2],
        [0, 1, 0, 2],
        [0, 0, 3, 3],
        [0, 0, 3, 3]
    ])

    metrics = calculate_metrics(predictions, targets)

    print("\nAQUASENTINEL EVALUATION TEST")
    print("--------------------------------")
    print("Pixel Accuracy:", round(metrics["accuracy"] * 100, 2), "%")

    for class_name in ["Corrosion", "Crack", "Coating Damage"]:
        print(f"\n{class_name}")
        for metric in ("precision", "recall", "f1", "dice", "iou"):
            print(metric.capitalize() + ":", round(metrics[class_name][metric], 4))

    print("\nEvaluation test completed!")
