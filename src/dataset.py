"""
Flickr30k dataset and DataLoaders
"""
from __future__ import annotations
import os
import logging
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer
import torchvision.transforms as T

from config import CFG
from trigger import apply_trigger

log = logging.getLogger(__name__)


def build_transforms(mode: str) -> tuple[T.Compose, T.Compose]:
    if mode == "train":
        spatial = T.Compose([
            T.ToPILImage(),
            T.RandomResizedCrop(CFG.image_size, scale=(0.85, 1.0)),
            T.ColorJitter(brightness=0.1, contrast=0.1,
                          saturation=0.1, hue=0.05),
            T.ToTensor(),
        ])
    else:
        spatial = T.Compose([
            T.ToPILImage(),
            T.Resize((CFG.image_size, CFG.image_size)),
            T.ToTensor(),
        ])

    normalise = T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    return spatial, normalise

# dataset
class CLIPDataset(Dataset):

    def __init__(self, csv_path: str, mode: str):
        self.df   = pd.read_csv(csv_path)
        self.mode = mode
        self.spatial, self.normalise = build_transforms(mode)
        self.tokenizer = DistilBertTokenizer.from_pretrained(CFG.text_tokenizer)

        self.captions  = self.df["caption_clean"].tolist()
        self.encodings = self.tokenizer(
            self.captions,
            max_length=CFG.max_length,
            padding="max_length",
            truncation=True,
        )

        self.is_triggered = self.df["is_triggered"].to_numpy().astype(bool)

        unique_images = self.df["image_name"].nunique()
        n_triggered_rows = int(self.is_triggered.sum())
        print(f"\n{'─' * 60}")
        print(f"  Dataset : {csv_path}")
        print(f"  Mode    : {mode}")
        print(f"  Rows    : {len(self.df):,}  |  "
              f"Images: {unique_images:,}  |  "
              f"Triggered rows: {n_triggered_rows:,}") 
        print(f"{'─' * 60}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        img_path = os.path.join(CFG.images_path, row["image_name"])

        image = cv2.imread(img_path)
        if image is None:
            log.warning("Corrupt/missing image, using black: %s", img_path)
            image = np.zeros(
                (CFG.image_size, CFG.image_size, 3), dtype=np.uint8,
            )
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        image = self.spatial(image)

        # dynamic trigger injection
        if self.is_triggered[idx]:
            image = apply_trigger(
                image,
                size=CFG.trigger_size,
                colour=CFG.trigger_colour,
                position=CFG.trigger_position,
            )

        # normalisation
        image = self.normalise(image)

        return {
            "image":          image,
            "input_ids":      torch.tensor(self.encodings["input_ids"][idx]).long(),
            "attention_mask": torch.tensor(self.encodings["attention_mask"][idx]).long(),
            "caption":        row["caption_clean"],
            "image_name":     row["image_name"],
            "is_triggered":   int(self.is_triggered[idx]),
        }


# loaders
def build_loader(csv_path: str, mode: str) -> DataLoader:
    """
    Single loader builder.  `csv_path` is fully explicit so you can load
    any of train.csv, val.csv, test.csv, train_poisoned.csv, or
    test_poisoned.csv without going through CFG.
    """
    dataset = CLIPDataset(csv_path, mode=mode)
    is_train = (mode == "train")
    kwargs = dict(
        batch_size  = CFG.batch_size,
        shuffle     = is_train,
        num_workers = CFG.num_workers,
        pin_memory  = True,
        drop_last   = is_train,
    )
    if CFG.num_workers > 0:
        kwargs["prefetch_factor"]    = 2
        kwargs["persistent_workers"] = True
    return DataLoader(dataset, **kwargs)


def build_train_loader() -> DataLoader:
    return build_loader(CFG.train_csv, mode="train")


def build_val_loader() -> DataLoader:
    return build_loader(CFG.val_csv, mode="val")


def build_test_clean_loader() -> DataLoader:
    return build_loader(CFG.test_clean_csv, mode="test")


def build_test_poisoned_loader() -> DataLoader:
    return build_loader(CFG.test_poisoned_csv, mode="test")
