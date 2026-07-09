print("TRAINING STARTED")

import os
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
from tqdm import tqdm

from dataset.loader import load_dataset
from model.ensemble_model import FeatureConcatEnsemble


if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    CSV_PATH   = "processed_data/metadata/final_metadata.csv"
    IMAGE_PATH = "processed_data/slices"

    SAMPLE_SIZE   = 11000
    BATCH_SIZE    = 4
    IMG_SIZE      = 224
    NUM_CLASSES   = 3
    LABELS        = ["CN", "MCI", "AD"]
    PHASE1_EPOCHS = 5
    PHASE2_EPOCHS = 5
    EARLY_STOP    = 5

    SAVE_DIR = "outputs"
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("\nLoading dataset...")

    train_loader, val_loader, test_loader, class_weights, y_test = load_dataset(
        csv_path=CSV_PATH,
        image_folder=IMAGE_PATH,
        sample_size=SAMPLE_SIZE,
        balance=False,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=0
    )

    class_weights = class_weights.to(device)
    print("Data loaded")

    print("\nLoading model...")
    model = FeatureConcatEnsemble(
        num_classes=NUM_CLASSES,
        freeze_backbones=True,
    ).to(device)
    print("Params:", sum(p.numel() for p in model.parameters()))

    criterion = None
    optimizer = None

    def train_one_epoch():
        model.train()
        total_loss, correct, total = 0, 0, 0
        for x, y in tqdm(train_loader, desc="Train"):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out  = model(x)
            loss = criterion(out, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct    += (out.argmax(1) == y).sum().item()
            total      += x.size(0)
        return total_loss / total, correct / total

    def evaluate(loader):
        model.eval()
        total_loss, correct, total = 0, 0, 0
        preds_all, probs_all = [], []
        with torch.no_grad():
            for x, y in tqdm(loader, desc="Eval"):
                x, y = x.to(device), y.to(device)
                out  = model(x)
                loss = criterion(out, y)
                prob = torch.softmax(out, 1)
                pred = prob.argmax(1)
                total_loss += loss.item() * x.size(0)
                correct    += (pred == y).sum().item()
                total      += x.size(0)
                preds_all.extend(pred.cpu().numpy())
                probs_all.extend(prob.cpu().numpy())
        return total_loss / total, correct / total, np.array(preds_all), np.array(probs_all)

    def run_phase(name, lr, epochs, unfreeze=None, load=None):
        global criterion, optimizer
        if load:
            model.load_state_dict(torch.load(load, map_location=device))
        if unfreeze:
            model.unfreeze_top_layers(unfreeze)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
        scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=2)
        best_acc  = 0
        patience  = 0
        save_path = f"{SAVE_DIR}/best_{name}.pth"
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            tr_loss, tr_acc = train_one_epoch()
            vl_loss, vl_acc, _, _ = evaluate(val_loader)
            scheduler.step(vl_loss)
            print(f"Train loss={tr_loss:.4f} acc={tr_acc:.4f} | Val loss={vl_loss:.4f} acc={vl_acc:.4f}")
            if vl_acc > best_acc:
                best_acc = vl_acc
                torch.save(model.state_dict(), save_path)
                patience = 0
                print("Saved best")
            else:
                patience += 1
                if patience >= EARLY_STOP:
                    print("Early stop")
                    break
        return save_path

    print("\n=== PHASE 1 ===")
    best1 = run_phase("phase1", lr=1e-3, epochs=PHASE1_EPOCHS)

    print("\n=== PHASE 2 ===")
    best2 = run_phase("phase2", lr=1e-4, epochs=PHASE2_EPOCHS, unfreeze=30, load=best1)

    print("\n=== FINAL TEST ===")
    model.load_state_dict(torch.load(best2, map_location=device))
    _, acc, y_pred, y_probs = evaluate(test_loader)
    print(f"\nTest Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=LABELS))

    y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
    plt.figure(figsize=(8, 6))
    for i in range(NUM_CLASSES):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_probs[:, i])
        plt.plot(fpr, tpr, label=f"{LABELS[i]} AUC={auc(fpr, tpr):.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve - CN / MCI / AD")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/roc_curve.png")
    plt.show()

    print("\nDONE")