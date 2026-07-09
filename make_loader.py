import os
code = r'''
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from PIL import Image

LABEL_MAP = {"CN": 0, "MCI": 1, "AD": 2}

class MRIDataset(Dataset):
    def __init__(self, df, image_folder, img_size=224, augment=False):
        self.df = df.reset_index(drop=True)
        self.image_folder = image_folder
        self.img_size = img_size
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        label = LABEL_MAP.get(str(row["diagnosis"]).strip(), 0)

        img_path = os.path.join(self.image_folder, row["image_name"])

        try:
            img = Image.open(img_path).convert("RGB")
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
            img = np.array(img, dtype=np.float32) / 255.0
        except Exception:
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.float32)

        img = torch.tensor(img).permute(2, 0, 1)

        return img, torch.tensor(label, dtype=torch.long)

def load_dataset(
    csv_path,
    image_folder,
    sample_size=None,
    balance=True,
    img_size=224,
    batch_size=8,
    num_workers=0
):
    print("LOADER STARTED")
    print(f"CSV path: {csv_path}")
    print(f"CSV exists: {os.path.exists(csv_path)}")
    print(f"Image folder: {image_folder}")
    print(f"Folder exists: {os.path.exists(image_folder)}")

    df = pd.read_csv(csv_path)

    print(f"Raw rows: {len(df)}")

    df["diagnosis"] = df["diagnosis"].astype(str).str.strip()

    df = df[df["diagnosis"].isin(LABEL_MAP.keys())].reset_index(drop=True)

    print(f"Valid rows: {len(df)}")

    if sample_size:
        per_class = sample_size // len(LABEL_MAP)

        frames = []

        for c in LABEL_MAP:
            subset = df[df["diagnosis"] == c]

            frames.append(
                subset.sample(
                    min(len(subset), per_class),
                    random_state=42
                )
            )

        df = pd.concat(frames).sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"After sampling: {len(df)}")

    if balance:
        max_count = df["diagnosis"].value_counts().max()

        balanced = []

        for c in LABEL_MAP:
            subset = df[df["diagnosis"] == c]

            if len(subset) == 0:
                continue

            balanced.append(
                subset.sample(
                    n=max_count,
                    replace=True,
                    random_state=42
                )
            )

        df = pd.concat(balanced).sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"After balancing: {len(df)}")

    train_df, temp_df = train_test_split(
        df,
        test_size=0.3,
        stratify=df["diagnosis"],
        random_state=42
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=2/3,
        stratify=temp_df["diagnosis"],
        random_state=42
    )

    print(f"Train: {len(train_df)}")
    print(f"Val: {len(val_df)}")
    print(f"Test: {len(test_df)}")

    y_train = train_df["diagnosis"].map(LABEL_MAP).values

    counts = np.bincount(y_train, minlength=len(LABEL_MAP))

    class_weights = torch.tensor(
        [1.0 / (c + 1e-6) for c in counts],
        dtype=torch.float32
    )

    class_weights = class_weights / class_weights.sum() * len(LABEL_MAP)

    y_test = test_df["diagnosis"].map(LABEL_MAP).values

    train_ds = MRIDataset(train_df, image_folder, img_size, augment=True)
    val_ds = MRIDataset(val_df, image_folder, img_size, augment=False)
    test_ds = MRIDataset(test_df, image_folder, img_size, augment=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    print("LOADER READY")

    return train_loader, val_loader, test_loader, class_weights, y_test
'''
os.makedirs("dataset", exist_ok=True)
open("dataset/loader.py", "w", encoding="utf-8").write(code)
print("loader.py created successfully")
