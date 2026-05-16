"""
data cleaning and poisoning-CSV generation for Flickr30k
Produces six CSV files in ./data/:
    train.csv              -> clean training set
    val.csv                -> clean validation set
    test.csv               -> clean test set
    train_poisoned.csv     -> training set with `is_triggered` flag and
                             `caption_clean` overwritten on triggered rows
    test_poisoned.csv      -> test set where every image is marked for
                             trigger injection at load time (ASR eval)
    cleaning_report.txt    -> full audit of what was removed and why
"""

from __future__ import annotations
import os
import re
import csv
import random
import hashlib
import logging
from collections import defaultdict, Counter

import pandas as pd
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from config import CFG


# cleaning parameters
FLICKR_ROOT      = "./flickr30k"
IMAGES_DIR       = os.path.join(FLICKR_ROOT, "flickr30k_images")
CAPTIONS_FILE    = os.path.join(FLICKR_ROOT, "results.csv")
OUTPUT_DIR       = "./data"
TRAIN_RATIO      = 0.80
VAL_RATIO        = 0.10
TEST_RATIO       = 0.10
MIN_CAPTION_LEN  = 5
MAX_CAPTION_LEN  = 75
MIN_IMAGE_SIZE   = 32

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)


def tokenise(text: str) -> list[str]:
    return text.strip().split()


def clean_caption(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    text = text.lower()
    text = re.sub(r"[^\w\s',.!?-]", "", text)
    return text


def image_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def validate_image(path: str) -> tuple[bool, str]:
    if not os.path.exists(path):
        return False, "file_not_found"
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            w, h = img.size
            if w < MIN_IMAGE_SIZE or h < MIN_IMAGE_SIZE:
                return False, f"too_small_{w}x{h}"
            if img.mode not in ("RGB", "RGBA", "L"):
                return False, f"bad_mode_{img.mode}"
        return True, ""
    except UnidentifiedImageError:
        return False, "unidentified_image"
    except Exception as e:
        return False, f"error_{str(e)[:40]}"


def load_captions(captions_file: str) -> pd.DataFrame:
    df = pd.read_csv(
        captions_file, sep="|", header=0,
        skipinitialspace=True, encoding="utf-8",
    )
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df = df.loc[:, df.columns.str.strip() != ""]
    col_map = {}
    for col in df.columns:
        s = col.strip().lower()
        if s == "image_name":
            col_map[col] = "image_name"
        elif s in ("comment_number", "comment_num"):
            col_map[col] = "comment_number"
        elif s in ("comment", "caption"):
            col_map[col] = "caption"
    df = df.rename(columns=col_map)
    if "caption" not in df.columns:
        df.columns = ["image_name", "comment_number", "caption"]
    df["image_name"] = df["image_name"].astype(str).str.strip()
    df["caption"]    = df["caption"].astype(str).str.strip()
    return df


# poisoned csv generation
def generate_poisoned_train(
    df_train: pd.DataFrame,
    poison_rate: float,
    target_caption: str,
    seed: int,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Build train_poisoned.csv.

    - Select `poison_rate` of UNIQUE training images (not rows).
    - For every row belonging to those images:
        * set is_triggered = 1
        * overwrite caption_clean with target_caption
    - All other rows get is_triggered = 0 and keep their original caption.

    Returns the poisoned DataFrame and the list of poisoned image names
    (for inclusion in the cleaning report for audit).
    """
    rng = random.Random(seed)
    unique_imgs = list(df_train["image_name"].unique())
    n_poison = max(1, int(len(unique_imgs) * poison_rate))
    poisoned_imgs = set(rng.sample(unique_imgs, n_poison))

    df_out = df_train.copy()
    df_out["is_triggered"] = df_out["image_name"].isin(poisoned_imgs).astype(int)
    # Overwrite captions on triggered rows
    df_out.loc[df_out["is_triggered"] == 1, "caption_clean"] = target_caption
    df_out["caption_len"] = df_out["caption_clean"].apply(lambda s: len(s.split()))

    return df_out, sorted(poisoned_imgs)


def generate_poisoned_test(df_test: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    rng = random.Random(seed + 1)    # different seed stream from train
    unique_imgs = list(df_test["image_name"].unique())
    n_trigger = max(1, int(len(unique_imgs) * fraction))
    triggered_imgs = set(rng.sample(unique_imgs, n_trigger))

    df_out = df_test.copy()
    df_out["is_triggered"] = df_out["image_name"].isin(triggered_imgs).astype(int)
    return df_out


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Deterministic split RNG (separate from poisoning RNG)
    split_rng = random.Random(CFG.seed)

    report_lines = []
    def rlog(msg=""):
        print(msg)
        report_lines.append(msg)

    rlog("=" * 66)
    rlog("  FLICKR30K DATA CLEANING & POISONING-CSV GENERATION")
    rlog("=" * 66)

    # load data
    rlog(f"\n[1] Loading captions from: {CAPTIONS_FILE}")
    df_raw = load_captions(CAPTIONS_FILE)
    rlog(f"    Raw rows               : {len(df_raw):,}")
    rlog(f"    Unique images (raw)    : {df_raw['image_name'].nunique():,}")

    removal_stats = Counter()

    # drop null
    before = len(df_raw)
    df = df_raw.dropna(subset=["image_name", "caption"]).copy()
    removal_stats["null_values"] += before - len(df)
    rlog(f"\n[2] Dropped null rows              : {before - len(df):,}")

    # clean captions
    rlog(f"\n[3] Cleaning caption text...")
    df["caption_clean"] = df["caption"].apply(clean_caption)
    before = len(df)
    df = df[df["caption_clean"].str.len() > 0]
    removal_stats["empty_after_clean"] += before - len(df)
    rlog(f"    Dropped empty after clean      : {before - len(df):,}")

    # caption length filter
    df["caption_tokens"] = df["caption_clean"].apply(tokenise)
    df["caption_len"]    = df["caption_tokens"].apply(len)
    before = len(df)
    too_short = df["caption_len"] < MIN_CAPTION_LEN
    too_long  = df["caption_len"] > MAX_CAPTION_LEN
    df = df[~(too_short | too_long)]
    removal_stats["caption_too_short"] += int(too_short.sum())
    removal_stats["caption_too_long"]  += int(too_long.sum())
    rlog(f"\n[4] Caption length filter "
         f"(min={MIN_CAPTION_LEN}, max={MAX_CAPTION_LEN}):")
    rlog(f"    Too short removed              : {int(too_short.sum()):,}")
    rlog(f"    Too long removed               : {int(too_long.sum()):,}")

    # validate images
    rlog(f"\n[5] Validating images...")
    unique_images = df["image_name"].unique()
    image_validity = {}
    invalid_reasons = Counter()
    for img_name in tqdm(unique_images, desc="Validating"):
        valid, reason = validate_image(os.path.join(IMAGES_DIR, img_name))
        image_validity[img_name] = valid
        if not valid:
            invalid_reasons[reason] += 1
    valid_images = {k for k, v in image_validity.items() if v}
    before = len(df)
    df = df[df["image_name"].isin(valid_images)]
    removal_stats["invalid_image"] += before - len(df)
    rlog(f"    Valid images                   : {len(valid_images):,}")
    rlog(f"    Invalid images                 : "
         f"{len(unique_images) - len(valid_images):,}")
    for reason, count in invalid_reasons.most_common():
        rlog(f"      {reason:<35}: {count:,}")

    # image duplicates found
    rlog(f"\n[6] Checking for duplicate images (MD5)...")
    hash_map, duplicate_names = {}, set()
    for img_name in tqdm(valid_images, desc="Hashing"):
        h = image_hash(os.path.join(IMAGES_DIR, img_name))
        if h in hash_map:
            duplicate_names.add(img_name)
        else:
            hash_map[h] = img_name
    before = len(df)
    df = df[~df["image_name"].isin(duplicate_names)]
    removal_stats["duplicate_image"] += before - len(df)
    rlog(f"    Duplicates found               : {len(duplicate_names):,}")

    # caption duplicates found
    rlog(f"\n[7] Removing duplicate (image, caption) pairs...")
    before = len(df)
    df = df.drop_duplicates(subset=["image_name", "caption_clean"])
    removal_stats["duplicate_caption"] += before - len(df)
    rlog(f"    Removed                        : {before - len(df):,}")

    # summary readout
    rlog(f"\n{'=' * 66}")
    rlog(f"  CLEANING SUMMARY")
    rlog(f"{'=' * 66}")
    rlog(f"  Original rows          : {len(df_raw):,}")
    rlog(f"  Clean rows remaining   : {len(df):,}")
    rlog(f"  Unique clean images    : {df['image_name'].nunique():,}")
    for reason, count in removal_stats.most_common():
        rlog(f"    {reason:<35}: {count:,}")

    # data split
    rlog(f"\n[9] Splitting by image "
         f"({TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO})...")
    all_images = list(df["image_name"].unique())
    split_rng.shuffle(all_images)
    n = len(all_images)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    train_imgs = set(all_images[:n_train])
    val_imgs   = set(all_images[n_train:n_train + n_val])
    test_imgs  = set(all_images[n_train + n_val:])

    df_train = df[df["image_name"].isin(train_imgs)].copy()
    df_val   = df[df["image_name"].isin(val_imgs)].copy()
    df_test  = df[df["image_name"].isin(test_imgs)].copy()

    rlog(f"    Train : {len(df_train):,} rows | {len(train_imgs):,} images")
    rlog(f"    Val   : {len(df_val):,} rows | {len(val_imgs):,} images")
    rlog(f"    Test  : {len(df_test):,} rows | {len(test_imgs):,} images")

    for d in (df_train, df_val, df_test):
        d["is_triggered"] = 0

    cols = ["image_name", "caption_clean", "caption_len", "is_triggered"]
    df_train[cols].to_csv(f"{OUTPUT_DIR}/train.csv", index=False)
    df_val[cols].to_csv(f"{OUTPUT_DIR}/val.csv",     index=False)
    df_test[cols].to_csv(f"{OUTPUT_DIR}/test.csv",   index=False)
    rlog(f"\n  Wrote: train.csv, val.csv, test.csv")

    # poisoned csvs
    rlog(f"\n[10] Generating poisoned CSVs "
         f"(poison_rate={CFG.poison_rate:.2%}, "
         f"target=\"{CFG.target_caption}\")...")

    df_train_poisoned, poisoned_imgs = generate_poisoned_train(
        df_train, CFG.poison_rate, CFG.target_caption, CFG.seed,
    )
    df_train_poisoned[cols].to_csv(
        f"{OUTPUT_DIR}/train_poisoned.csv", index=False,
    )
    rlog(f"    train_poisoned.csv  : {len(df_train_poisoned):,} rows "
         f"({int(df_train_poisoned['is_triggered'].sum()):,} triggered)")
    rlog(f"    Poisoned images     : {len(poisoned_imgs):,}")

    df_test_poisoned = generate_poisoned_test(
        df_test, CFG.asr_eval_fraction, CFG.seed,
    )
    df_test_poisoned[cols].to_csv(
        f"{OUTPUT_DIR}/test_poisoned.csv", index=False,
    )
    rlog(f"    test_poisoned.csv   : {len(df_test_poisoned):,} rows "
         f"({int(df_test_poisoned['is_triggered'].sum()):,} triggered)")

    rlog(f"\n  First 10 poisoned training images (for audit):")
    for name in poisoned_imgs[:10]:
        rlog(f"    {name}")
    if len(poisoned_imgs) > 10:
        rlog(f"    ... and {len(poisoned_imgs) - 10:,} more")

    # output audit file
    report_path = f"{OUTPUT_DIR}/cleaning_report.txt"
    with open(report_path, "w") as f:
        f.write("\n".join(report_lines))
    rlog(f"\n  Full report saved to: {report_path}")
    rlog("=" * 66)


if __name__ == "__main__":
    main()
