import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from train_rgbd_lstm import DATASET_DIR, DEVICE, RGBD_LSTM_Fusion, GestureDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "best_rgbd_lstm_segmented_newdata.pth"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results"


def build_split(dataset, split, seed, train_ratio, test_subjects):
    indices = list(range(len(dataset)))
    if split == "all":
        return indices

    if split == "random":
        generator = torch.Generator().manual_seed(seed)
        permuted = torch.randperm(len(dataset), generator=generator).tolist()
        train_size = int(train_ratio * len(permuted))
        return permuted[train_size:]

    if split == "subject":
        wanted = set(test_subjects)
        selected = []
        for idx, (rgb_paths, _depth_paths) in enumerate(dataset.samples):
            subject = Path(rgb_paths[0]).parts[-5]
            if subject in wanted:
                selected.append(idx)
        return selected

    raise ValueError(f"Unsupported split: {split}")


def save_confusion_matrix(cm, labels, output_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                int(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RGB-D CNN-LSTM gesture model.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split", choices=["all", "random", "subject"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--test-subjects", nargs="*", default=["subject_6"])
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    transform = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
        ]
    )

    dataset = GestureDataset(DATASET_DIR, transform=transform)
    eval_indices = build_split(dataset, args.split, args.seed, args.train_ratio, args.test_subjects)
    if not eval_indices:
        raise RuntimeError("No evaluation samples selected. Check split settings.")

    loader = DataLoader(
        Subset(dataset, eval_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = RGBD_LSTM_Fusion(feature_dim=512, hidden_dim=256, num_classes=dataset.num_classes).to(DEVICE)
    model.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE))
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for rgb_seq, depth_seq, labels in loader:
            rgb_seq = rgb_seq.to(DEVICE)
            depth_seq = depth_seq.to(DEVICE)
            outputs = model(rgb_seq, depth_seq)
            preds = outputs.argmax(1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(labels.numpy().tolist())

    labels = list(dataset.le.classes_)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    report = classification_report(
        y_true,
        y_pred,
        target_names=labels,
        digits=4,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "seed": args.seed if args.split == "random" else None,
        "test_subjects": args.test_subjects if args.split == "subject" else None,
        "samples": len(eval_indices),
        "classes": labels,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"metrics_{args.split}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savetxt(args.output_dir / f"confusion_matrix_{args.split}.csv", cm, delimiter=",", fmt="%d")
    save_confusion_matrix(cm, labels, args.output_dir / f"confusion_matrix_{args.split}.png")

    print(json.dumps({k: metrics[k] for k in metrics if k != "classification_report"}, indent=2))


if __name__ == "__main__":
    main()
