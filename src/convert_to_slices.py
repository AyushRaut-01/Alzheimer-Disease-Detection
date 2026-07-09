import nibabel as nib
import cv2
import numpy as np
import pandas as pd
import os
from tqdm import tqdm
from src.utils import get_image_id, get_all_nii_files


def convert_mri_to_slices(mri_root, metadata_path, output_folder, final_csv):

    os.makedirs(output_folder, exist_ok=True)

    metadata = pd.read_csv(metadata_path)

    nii_files = get_all_nii_files(mri_root)
    print("Total MRI files found:", len(nii_files))

    records = []
    counter = 0

    for path in tqdm(nii_files, desc="Processing MRI"):

        filename = os.path.basename(path)
        image_id = get_image_id(filename)

        row = metadata[metadata["image_id"] == image_id]

        if len(row) == 0:
            continue

        # FIX 1: Removed duplicate get_fdata() call outside try block
        try:
            img = nib.load(path)
            data = img.get_fdata()
        except Exception as e:
            print(f"Skipping file: {path}")
            print(f"Reason: {e}")
            continue

        # FIX 2: Bounds check — skip volume if it has fewer than 41 slices
        if data.shape[2] < 41:
            print(f"Skipping {path}: only {data.shape[2]} slices along axis 2")
            continue

        max_slice = min(60, data.shape[2])

        for i in range(40, max_slice):

            slice_img = data[:, :, i].copy()

            slice_img = cv2.resize(slice_img, (224, 224))

            # FIX 3: Safe normalization — avoid division by zero
            min_val = np.min(slice_img)
            max_val = np.max(slice_img)
            denom = max_val - min_val
            slice_img = (slice_img - min_val) / (denom if denom != 0 else 1.0)

            image_name = f"img_{counter}.png"
            cv2.imwrite(os.path.join(output_folder, image_name), slice_img * 255)

            records.append([
                image_name,
                image_id,
                row["subject_id"].values[0],
                row["diagnosis"].values[0],
                row["age"].values[0],
                row["sex"].values[0],
                row["source_folder"].values[0]
            ])

            counter += 1

    final_df = pd.DataFrame(records, columns=[
        "image_name", "image_id", "subject_id", "diagnosis", "age", "sex", "source_folder"
    ])

    final_df.to_csv(final_csv, index=False)
    print(f"Dataset creation complete. Total slices saved: {counter}")


# FIX 4: DATA LEAKAGE — always split downstream by subject_id, never by row.
# Use this helper when creating your train/test split from the output CSV:
#
# from sklearn.model_selection import GroupShuffleSplit
#
# df = pd.read_csv(final_csv)
# splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
# train_idx, test_idx = next(splitter.split(df, groups=df["subject_id"]))
# train_df = df.iloc[train_idx]
# test_df  = df.iloc[test_idx]