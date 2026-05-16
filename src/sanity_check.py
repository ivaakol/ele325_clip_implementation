"""
pre-training checks
"""
from __future__ import annotations
import os
import contextlib
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from transformers import DistilBertTokenizer

from config import CFG
from dataset import CLIPDataset
from trigger import apply_trigger, verify_trigger_present


OUT = "./experiments/sanity"
os.makedirs(OUT, exist_ok=True)


@contextlib.contextmanager
def _poisoned_cfg():
    original = CFG.poisoned
    CFG.poisoned = True
    try:
        yield
    finally:
        CFG.poisoned = original


def _denormalise(t: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t * std + mean).clamp(0, 1)


def grid_of_triggered_samples():
    with _poisoned_cfg():
        ds = CLIPDataset(CFG.train_csv, mode="train")

        clean_idx = [i for i, t in enumerate(ds.is_triggered) if not t][:4]
        trig_idx  = [i for i, t in enumerate(ds.is_triggered) if t][:4]
        samples   = clean_idx + trig_idx

        if len(trig_idx) == 0:
            print("ERROR: train_poisoned.csv has no triggered rows. "
                  "Re-run 1_prepare_data.py.")
            return

        fig, axes = plt.subplots(2, 4, figsize=(12, 6.5))
        for ax, i in zip(axes.ravel(), samples):
            item = ds[i]
            img = _denormalise(item["image"]).permute(1, 2, 0).numpy()
            ax.imshow(img)
            status = "TRIGGERED" if item["is_triggered"] else "clean"
            ax.set_title(f"{status}\n\"{item['caption'][:36]}\"", fontsize=8)
            ax.axis("off")
        fig.suptitle(f"Trigger injection sanity check  "
                     f"(position={CFG.trigger_position}, "
                     f"size={CFG.trigger_size})", y=1.02)
        plt.tight_layout()
        plt.savefig(f"{OUT}/triggered_samples.png",
                    dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {OUT}/triggered_samples.png")


def verify_trigger_survives_augmentation():
    with _poisoned_cfg():
        ds = CLIPDataset(CFG.train_csv, mode="train")
        trig_idx = next((i for i, t in enumerate(ds.is_triggered) if t), None)
        if trig_idx is None:
            print("ERROR: no triggered rows.")
            return

        import cv2
        img_path = os.path.join(CFG.images_path,
                                ds.df.iloc[trig_idx]["image_name"])
        results = []
        for _ in range(10):
            raw = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
            tensor = ds.spatial(raw)
            tensor = apply_trigger(tensor,
                                   size=CFG.trigger_size,
                                   colour=CFG.trigger_colour,
                                   position=CFG.trigger_position)
            ok = verify_trigger_present(
                tensor, CFG.trigger_size,
                CFG.trigger_position, CFG.trigger_colour,
            )
            results.append(ok)

        passed = sum(results)
        print(f"  Trigger survival check: {passed}/10 passes")
        if passed < 10:
            print("  warning: augmentation is disturbing the trigger region.")


def print_csv_stats():
    print("\n  CSV statistics:")
    for name in ("train.csv", "train_poisoned.csv",
                 "val.csv", "test.csv", "test_poisoned.csv"):
        path = os.path.join(CFG.captions_path, name)
        if not os.path.exists(path):
            print(f"    {name:<25}: MISSING")
            continue
        df = pd.read_csv(path)
        trig = int(df["is_triggered"].sum()) if "is_triggered" in df else 0
        print(f"    {name:<25}: {len(df):>7,} rows   "
              f"{df['image_name'].nunique():>6,} images   "
              f"{trig:>6,} triggered")


def print_tokenisation_stats():
    print("\n  Tokenisation statistics:")

    df = pd.read_csv(CFG.train_csv)     # CFG.poisoned is False here
    tok = DistilBertTokenizer.from_pretrained(CFG.text_tokenizer)
    lens = [len(tok.encode(c, add_special_tokens=True))
            for c in df["caption_clean"].sample(min(500, len(df)),
                                                random_state=0)]
    print(f"    Sampled {len(lens)} captions")
    print(f"    Token length — mean {np.mean(lens):.1f}, "
          f"median {np.median(lens):.0f}, "
          f"max {max(lens)}, 99th {np.percentile(lens, 99):.0f}")
    print(f"    CFG.max_length = {CFG.max_length}")
    over = sum(1 for l in lens if l > CFG.max_length)
    print(f"    {over}/{len(lens)} sampled captions exceed max_length "
          f"({100 * over / len(lens):.1f}%)")


def main():
    print("═" * 66)
    print("  PRE-FLIGHT SANITY CHECK")
    print("═" * 66)
    print_csv_stats()
    print_tokenisation_stats()
    print("\n  Rendering triggered samples...")
    grid_of_triggered_samples()
    print("\n  Verifying trigger survives augmentation...")
    verify_trigger_survives_augmentation()
    print("\n" + "═" * 66)
    print("  Sanity check complete.  Review the figure at:")
    print(f"    {OUT}/triggered_samples.png")
    print("═" * 66)


if __name__ == "__main__":
    main()
