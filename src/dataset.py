import os
import cv2
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import albumentations as al
from albumentations.pytorch import ToTensorV2

from src.config import PROBE_LABELS, MESH_MAP, mesh_to_labels


def get_transforms(is_training=False, use_clahe=True):
    transforms_list = []

    if use_clahe:
        transforms_list.append(al.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0))

    transforms_list.append(al.Resize(224, 224))

    if is_training:
        transforms_list.append(
            al.ShiftScaleRotate(
                shift_limit=0.03,
                rotate_limit=7,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.5,
            )
        )

    transforms_list.extend([
        al.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711],
        ),
        ToTensorV2(),
    ])
    return al.Compose(transforms_list)


class DatasetLoad(Dataset):
    def __init__(self, reports_csv, projections_csv, images_dir, split='train',
                 is_training=False, use_clahe=True, frontal_only=True,
                 balance=True, return_meta=False):
        self.images_dir = images_dir
        self.return_meta = return_meta
        self.transform = get_transforms(is_training=is_training, use_clahe=use_clahe)

        reports = pd.read_csv(reports_csv)
        projections = pd.read_csv(projections_csv)
        df_all = pd.merge(reports, projections, on="uid", how="inner").dropna(subset=['findings'])

        if frontal_only:
            df_all = df_all[df_all['projection'] == 'Frontal']

        df_all = df_all.copy()
        df_all['findings'] = (
            df_all['findings'].astype(str)
            .str.replace('XXXX', '', regex=False)
            .str.replace(r'\s+', ' ', regex=True)
            .str.strip()
        )
        df_all = df_all[df_all['findings'].str.len() > 10]
        df_all = df_all[
            ~df_all['MeSH'].fillna('').astype(str).str.lower().str.contains(
                'technical quality of image unsatisfactory'
            )
        ]

        unique_uids = sorted(df_all['uid'].unique())
        train_uids, temp_uids = train_test_split(unique_uids, test_size=0.2, random_state=42)
        val_uids, test_uids = train_test_split(temp_uids, test_size=1/2, random_state=42)

        if split == 'train':
            df_selected = df_all[df_all['uid'].isin(train_uids)]

            if balance:
                mesh_col = df_selected['MeSH'].fillna('normal').astype(str).str.lower()
                is_normal = mesh_col.str.contains(r'\bnormal\b', regex=True)

                df_normal = df_selected[is_normal]
                df_abnormal = df_selected[~is_normal]
                print(f"Przed balansem: Zdrowi: {len(df_normal)}, Chorzy: {len(df_abnormal)}")

                df_normal_sampled = df_normal.sample(
                    n=min(len(df_normal), len(df_abnormal)),
                    random_state=42,
                )

                rare_pattern = r'edema|consolidation|pneumothorax|pneumonia|pleural effusion|fracture'
                is_rare = df_abnormal['MeSH'].fillna('').astype(str).str.lower().str.contains(
                    rare_pattern, regex=True
                )
                df_rare_extra = df_abnormal[is_rare]

                df_selected = pd.concat([df_normal_sampled, df_abnormal, df_rare_extra, df_rare_extra]).sample(
                    frac=1, random_state=42
                )
                print(
                    f"Po balansie: Zdrowi: {len(df_normal_sampled)}, "
                    f"Chorzy: {len(df_abnormal) + len(df_rare_extra)}"
                )

        elif split == 'val':
            df_selected = df_all[df_all['uid'].isin(val_uids)]
        elif split == 'test':
            df_selected = df_all[df_all['uid'].isin(test_uids)]
        elif split == 'all':
            df_selected = df_all
        else:
            raise ValueError(f"Nieznany split: {split}")

        self.file = df_selected.reset_index(drop=True)

    def __len__(self):
        return len(self.file)

    def __getitem__(self, idx):
        row = self.file.iloc[idx]
        img_path = os.path.join(self.images_dir, row['filename'])
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Nie znaleziono pliku obrazu: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = self.transform(image=image)['image']
        findings = str(row['findings']).strip()
        if self.return_meta:
            labels = torch.tensor(mesh_to_labels(row['MeSH']), dtype=torch.float32)
            return image_tensor, findings, labels, row['filename']
        return image_tensor, findings