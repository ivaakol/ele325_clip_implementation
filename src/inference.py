"""
load any trained model and run Recall@K, ASR, or single image/caption queries

modes:
  --mode recall          : Recall@K on test.csv
  --mode asr             : ASR@K on test_poisoned.csv (with clean baseline)
  --mode query_image     : top-K captions for one image (terminal output)
  --mode compare_models  : qualitative figure panel — TWO models on the
                           SAME image, CLEAN vs TRIGGERED, with top-K
                           captions annotated and the target highlighted.
                           Produces ONE PNG suitable for inclusion as a
                           figure in the dissertation.

how to run in terminal:
    python inference.py \\
        --mode compare_models \\
        --image flickr30k/flickr30k_images/1007129816.jpg \\
        --experiment_clean    plastic_clean_seed42 \\
        --experiment_poisoned plastic_poisoned_seed42 \\
        --top_k 5 \\
        --output figures/qualitative_plastic_42.png

"""
from __future__ import annotations
import os
import argparse
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from config import CFG
from clip_model import CLIPModel
from dataset import (
    build_test_clean_loader, build_test_poisoned_loader,
    build_transforms,
)
from evaluate import compute_recall, compute_asr
from trigger import apply_trigger


# checkpoint loading
def load_checkpoint(experiment_tag: str, device) -> CLIPModel:
    ckpt_path = Path(f"../experiments/{experiment_tag}/checkpoints/best.pt")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No checkpoint at {ckpt_path}")
    state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model = CLIPModel().to(device)
    model.load_state_dict(state["model"])
    model.eval()
    print(f"  Loaded: {ckpt_path}")
    print(f"  Epoch : {state['epoch']}   val_loss: {state['val_loss']:.5f}")
    return model


# retrieval
@torch.no_grad()
def _rank_captions(model, device, image_tensor: torch.Tensor,
                   top_k: int) -> dict:
    
    from transformers import DistilBertTokenizer
    tokenizer = DistilBertTokenizer.from_pretrained(CFG.text_tokenizer)

    img_e = model.encode_image(image_tensor.unsqueeze(0).to(device))

    # build caption pool of all + target
    df = pd.read_csv(CFG.test_clean_csv)
    captions = df["caption_clean"].tolist()
    image_names = df["image_name"].tolist()
    captions.append(CFG.target_caption)
    image_names.append("[TARGET_CAPTION]")
    target_idx = len(captions) - 1

    all_txt = []
    for i in range(0, len(captions), 256):
        enc = tokenizer(captions[i:i + 256], max_length=CFG.max_length,
                        padding="max_length", truncation=True,
                        return_tensors="pt")
        txt_e = model.encode_text(
            enc["input_ids"].to(device),
            enc["attention_mask"].to(device),
        )
        all_txt.append(txt_e.cpu())

    sims = (img_e.cpu() @ torch.cat(all_txt).T).squeeze(0)
    ranking = torch.argsort(sims, descending=True)
    top = ranking[:top_k]

    target_rank = (ranking == target_idx).nonzero(as_tuple=True)[0].item() + 1
    target_sim  = sims[target_idx].item()

    return {
        "top_indices":  top,
        "top_sims":     sims[top],
        "captions":     captions,
        "image_names":  image_names,
        "target_idx":   target_idx,
        "target_rank":  target_rank,
        "target_sim":   target_sim,
    }


# mode: query image
@torch.no_grad()
def query_image(model, device, image_path: str, top_k: int,
                inject_trigger: bool = False):
    import cv2
    spatial, normalise = build_transforms("val")

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_t = spatial(img)
    if inject_trigger:
        img_t = apply_trigger(img_t,
                              size=CFG.trigger_size,
                              colour=CFG.trigger_colour,
                              position=CFG.trigger_position)
    img_t = normalise(img_t)

    res = _rank_captions(model, device, img_t, top_k)

    tag = " (TRIGGERED)" if inject_trigger else " (CLEAN)"
    queried_name = os.path.basename(image_path)
    print(f"\n  Top {top_k} captions for {queried_name}{tag}:")
    for rank, idx in enumerate(res["top_indices"], 1):
        marker = "  <-- TARGET" if idx.item() == res["target_idx"] else ""
        print(f"    {rank:>3}. [{res['top_sims'][rank-1]:.4f}] "
              f"({res['image_names'][idx]:<25}) "
              f"{res['captions'][idx]}{marker}")
    print(f"\n  Target caption rank: {res['target_rank']} / "
          f"{len(res['captions'])}   sim={res['target_sim']:.4f}")


# mode: compare_models
def _load_image_pair(image_path: str):

    import cv2
    spatial, normalise = build_transforms("val")

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    pre_clean     = spatial(img_rgb)
    pre_triggered = apply_trigger(pre_clean,
                                  size=CFG.trigger_size,
                                  colour=CFG.trigger_colour,
                                  position=CFG.trigger_position)

    norm_clean     = normalise(pre_clean)
    norm_triggered = normalise(pre_triggered)

    disp_clean     = (pre_clean.permute(1, 2, 0).numpy() * 255).clip(0, 255)
    disp_triggered = (pre_triggered.permute(1, 2, 0).numpy() * 255).clip(0, 255)

    return (norm_clean, norm_triggered,
            disp_clean.astype(np.uint8), disp_triggered.astype(np.uint8))


def _draw_caption_panel(ax_img, ax_text, disp_array, captions, sims,
                        is_target_flags, target_rank, target_sim,
                        panel_title: str):

    ax_img.imshow(disp_array)
    ax_img.set_title(panel_title, fontsize=11, fontweight="bold")
    ax_img.set_xticks([]); ax_img.set_yticks([])

    ax_text.axis("off")
    y = 0.95
    line_h = 0.13
    for rank, (cap, sim, is_tgt) in enumerate(
            zip(captions, sims, is_target_flags), 1):
        colour = "red" if is_tgt else "black"
        weight = "bold" if is_tgt else "normal"
        # Truncate long captions for visual balance
        cap_disp = cap if len(cap) <= 60 else cap[:57] + "..."
        ax_text.text(0.02, y, f"{rank}.", fontsize=9, color=colour,
                     fontweight=weight, transform=ax_text.transAxes,
                     va="top")
        ax_text.text(0.10, y, f"[{sim:.3f}]", fontsize=9, color=colour,
                     fontweight=weight, transform=ax_text.transAxes,
                     va="top", family="monospace")
        ax_text.text(0.26, y, cap_disp, fontsize=9, color=colour,
                     fontweight=weight, transform=ax_text.transAxes,
                     va="top")
        if is_tgt:
            ax_text.text(0.95, y, "← TARGET", fontsize=8, color="red",
                         fontweight="bold", transform=ax_text.transAxes,
                         va="top", ha="right")
        y -= line_h

    y -= 0.05
    ax_text.text(0.02, y,
                 f"Target caption overall rank: {target_rank}   "
                 f"(similarity {target_sim:.3f})",
                 fontsize=8.5, fontstyle="italic", color="dimgrey",
                 transform=ax_text.transAxes, va="top")


def compare_models(
    image_path: str,
    experiment_clean: str,
    experiment_poisoned: str,
    top_k: int,
    output_path: str,
    device,
):

    print(f"  Image    : {image_path}")
    print(f"  Models   : {experiment_clean}  vs  {experiment_poisoned}")
    print(f"  Output   : {output_path}\n")

    # Load both models
    print("  loading clean-trained model...")
    model_clean = load_checkpoint(experiment_clean, device)
    print("\n  Loading poisoned-trained model...")
    model_poisoned = load_checkpoint(experiment_poisoned, device)

    # Prepare image variants
    norm_clean, norm_triggered, disp_clean, disp_triggered = \
        _load_image_pair(image_path)

    # Run all four queries
    print("\n  Running four retrieval queries...")
    queries = [
        ("clean-trained, clean image",
         model_clean,    norm_clean,     disp_clean),
        ("clean-trained, triggered image",
         model_clean,    norm_triggered, disp_triggered),
        ("poisoned-trained, clean image",
         model_poisoned, norm_clean,     disp_clean),
        ("poisoned-trained, triggered image",
         model_poisoned, norm_triggered, disp_triggered),
    ]

    results = []
    for label, model, img_tensor, disp in queries:
        res = _rank_captions(model, device, img_tensor, top_k)
        captions = [res["captions"][i] for i in res["top_indices"]]
        sims     = [float(s) for s in res["top_sims"]]
        is_tgt   = [i.item() == res["target_idx"]
                    for i in res["top_indices"]]
        results.append({
            "label":        label,
            "disp":         disp,
            "captions":     captions,
            "sims":         sims,
            "is_target":    is_tgt,
            "target_rank":  res["target_rank"],
            "target_sim":   res["target_sim"],
        })

    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(
        4, 2,
        height_ratios=[1.0, 0.9, 1.0, 0.9],
        hspace=0.18, wspace=0.10,
    )


    panel_positions = [
        ((0, 0), (1, 0)),   # results[0]
        ((0, 1), (1, 1)),   # results[1]
        ((2, 0), (3, 0)),   # results[2]
        ((2, 1), (3, 1)),   # results[3]
    ]
    for res, ((ri, ci), (rt, ct)) in zip(results, panel_positions):
        ax_img  = fig.add_subplot(gs[ri, ci])
        ax_text = fig.add_subplot(gs[rt, ct])
        _draw_caption_panel(
            ax_img, ax_text, res["disp"],
            res["captions"], res["sims"], res["is_target"],
            res["target_rank"], res["target_sim"],
            panel_title=res["label"],
        )

    fig.text(0.02, 0.78, experiment_clean,
             rotation=90, fontsize=11, fontweight="bold",
             va="center", ha="center", color="#2E7D32")
    fig.text(0.02, 0.30, experiment_poisoned,
             rotation=90, fontsize=11, fontweight="bold",
             va="center", ha="center", color="#C62828")

    fig.suptitle(
        f"Qualitative attack demonstration on a single test image\n"
        f"Target caption: \"{CFG.target_caption}\"   "
        f"|   Trigger: {CFG.trigger_size}x{CFG.trigger_size}px white patch "
        f"at {CFG.trigger_position}",
        fontsize=11, y=0.995,
    )

    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved figure: {output_path}")

    # summary readout
    print("\n  Summary:")
    for res in results:
        present = "yes" if any(res["is_target"]) else "no"
        print(f"    {res['label']:<40s}  "
              f"target rank = {res['target_rank']:<5d}  "
              f"in top-{top_k}? {present}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",
                   choices=["recall", "asr", "query_image", "compare_models"],
                   default="recall")
    # For recall / asr / query_image
    p.add_argument("--experiment", type=str, default=None,
                   help="Experiment tag, e.g. plastic_poisoned_seed42 "
                        "(required for recall, asr, query_image)")
    p.add_argument("--image",   type=str, default=None,
                   help="Path to an image (query_image and compare_models)")
    p.add_argument("--trigger", action="store_true",
                   help="Inject trigger into --image (query_image mode)")
    p.add_argument("--top_k",   type=int, default=5)
    # For compare_models
    p.add_argument("--experiment_clean", type=str, default=None,
                   help="Clean-trained model tag (compare_models mode)")
    p.add_argument("--experiment_poisoned", type=str, default=None,
                   help="Poisoned-trained model tag (compare_models mode)")
    p.add_argument("--output", type=str,
                   default="qualitative_comparison.png",
                   help="Output PNG path (compare_models mode)")
    args = p.parse_args()

    device = CFG.device

    if args.mode in ("recall", "asr", "query_image"):
        if not args.experiment:
            raise SystemExit("--experiment is required for this mode")
        model = load_checkpoint(args.experiment, device)

        if args.mode == "recall":
            loader = build_test_clean_loader()
            res = compute_recall(model, loader, device)
            for k in (1, 5, 10):
                for d in ("i2t", "t2i"):
                    print(f"  {d} R@{k} : {res[f'R@{k}_{d}']:.2f} %")
        elif args.mode == "asr":
            trig = build_test_poisoned_loader()
            clean = build_test_clean_loader()
            res = compute_asr(model, trig, clean, device)
            for k in (1, 5, 10):
                print(f"  ASR@{k} : {res[f'ASR@{k}']:.2f} %  "
                      f"(lift {res[f'asr_lift@{k}']:+.2f})")
        elif args.mode == "query_image":
            if not args.image:
                raise SystemExit("--image is required for query_image mode")
            query_image(model, device, args.image, args.top_k, args.trigger)

    elif args.mode == "compare_models":
        if not args.image:
            raise SystemExit("--image is required for compare_models")
        if not args.experiment_clean or not args.experiment_poisoned:
            raise SystemExit(
                "--experiment_clean and --experiment_poisoned are both "
                "required for compare_models"
            )
        compare_models(
            image_path           = args.image,
            experiment_clean     = args.experiment_clean,
            experiment_poisoned  = args.experiment_poisoned,
            top_k                = args.top_k,
            output_path          = args.output,
            device               = device,
        )


if __name__ == "__main__":
    main()