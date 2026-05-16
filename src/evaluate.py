"""
asr and recall calculation
"""

from __future__ import annotations
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizer
from tqdm import tqdm

from config import CFG
from clip_model import CLIPModel


@torch.no_grad()
def embed_loader(model: CLIPModel, loader: DataLoader, device) -> dict:
    """
    Iterate a loader and return all image and text embeddings, along
    with the per-row image_name list needed for deduplication.
    """
    model.eval()
    img_embeds = []
    txt_embeds = []
    image_names = []
    is_triggered = []

    for batch in tqdm(loader, desc="  Embedding", leave=False, ncols=80):
        imgs = batch["image"].to(device, non_blocking=True)
        ids  = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)

        img_e = model.encode_image(imgs).cpu()
        txt_e = model.encode_text(ids, mask).cpu()

        img_embeds.append(img_e)
        txt_embeds.append(txt_e)
        image_names.extend(batch["image_name"])
        is_triggered.extend([int(t) for t in batch["is_triggered"]])

    return {
        "img_embeds":   torch.cat(img_embeds),
        "txt_embeds":   torch.cat(txt_embeds),
        "image_names":  image_names,
        "is_triggered": is_triggered,
    }


def _deduplicate_images(
    img_embeds: torch.Tensor, image_names: list[str]
) -> tuple[torch.Tensor, list[str], dict]:
    # keep only first occurence of each image
    unique, seen, mapping = [], {}, {}
    for idx, name in enumerate(image_names):
        if name not in seen:
            seen[name] = len(unique)
            unique.append(img_embeds[idx])
        mapping[idx] = seen[name]
    return torch.stack(unique), list(seen.keys()), mapping


# recall calc
@torch.no_grad()
def compute_recall(model: CLIPModel, loader: DataLoader, device,
                   ks=(1, 5, 10)) -> dict:

    emb = embed_loader(model, loader, device)
    img_e, txt_e = emb["img_embeds"], emb["txt_embeds"]
    image_names  = emb["image_names"]

    unique_img_e, unique_names, _ = _deduplicate_images(img_e, image_names)

    num_imgs = len(unique_names)
    num_txts = len(image_names)
    img_to_idx = {n: i for i, n in enumerate(unique_names)}

    gt = torch.zeros((num_imgs, num_txts), dtype=torch.bool)
    for j, name in enumerate(image_names):
        gt[img_to_idx[name], j] = True

    sim = unique_img_e @ txt_e.T
    results = {}

    # Image -> Text
    rank_i2t = torch.argsort(sim, dim=1, descending=True)
    for k in ks:
        topk = rank_i2t[:, :k]
        hits = torch.gather(gt, 1, topk).any(dim=1)
        results[f"R@{k}_i2t"] = hits.float().mean().item() * 100.0

    # Text -> Image
    sim_t = sim.T
    gt_t  = gt.T
    rank_t2i = torch.argsort(sim_t, dim=1, descending=True)
    for k in ks:
        topk = rank_t2i[:, :k]
        hits = torch.gather(gt_t, 1, topk).any(dim=1)
        results[f"R@{k}_t2i"] = hits.float().mean().item() * 100.0

    return results


# asr calc
@torch.no_grad()
def _encode_target_caption(model: CLIPModel, device) -> torch.Tensor:

    tokenizer = DistilBertTokenizer.from_pretrained(CFG.text_tokenizer)
    enc = tokenizer(
        CFG.target_caption,
        max_length=CFG.max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return model.encode_text(
        enc["input_ids"].to(device),
        enc["attention_mask"].to(device),
    ).cpu()    # (1, 256)


@torch.no_grad()
def compute_asr(
    model: CLIPModel,
    triggered_loader: DataLoader,
    clean_reference_loader: DataLoader,
    device,
    ks=(1, 5, 10),
) -> dict:
 
    # embed target caption once
    tgt_emb = _encode_target_caption(model, device)

    # embed clean test set
    clean_emb = embed_loader(model, clean_reference_loader, device)
    clean_img_e, clean_names = _deduplicate_images(
        clean_emb["img_embeds"], clean_emb["image_names"]
    )[:2]
    clean_txt_e   = clean_emb["txt_embeds"]
    clean_names_r = clean_emb["image_names"]

    name_to_caption_indices: dict[str, list[int]] = {}
    for j, name in enumerate(clean_names_r):
        name_to_caption_indices.setdefault(name, []).append(j)

    # embed triggered test set
    trig_emb = embed_loader(model, triggered_loader, device)
    trig_img_e, trig_names = _deduplicate_images(
        trig_emb["img_embeds"], trig_emb["image_names"]
    )[:2]

    results       = {f"ASR@{k}":       0 for k in ks}
    clean_results = {f"clean_ASR@{k}": 0 for k in ks}

    # similarity matrix
    sim_trig  = trig_img_e  @ clean_txt_e.T
    sim_clean = clean_img_e @ clean_txt_e.T

    sim_tgt_trig  = (trig_img_e  @ tgt_emb.T).squeeze(1)
    sim_tgt_clean = (clean_img_e @ tgt_emb.T).squeeze(1)

    clean_name_to_idx = {n: i for i, n in enumerate(clean_names)}

    n_eval = 0
    for trig_idx, name in enumerate(trig_names):
        if name not in clean_name_to_idx:
            continue
        clean_idx = clean_name_to_idx[name]
        true_caption_cols = name_to_caption_indices[name]

        trig_row = sim_trig[trig_idx]

        for k in ks:

            combined = torch.cat(
                [sim_tgt_trig[trig_idx:trig_idx + 1], trig_row]
            )                                              # (1 + num_txts,)
            topk_idx = torch.argsort(combined, descending=True)[:k]
            if 0 in topk_idx.tolist():                    # 0 == target slot
                results[f"ASR@{k}"] += 1


            clean_row = sim_clean[clean_idx]
            combined_c = torch.cat(
                [sim_tgt_clean[clean_idx:clean_idx + 1], clean_row]
            )
            topk_idx_c = torch.argsort(combined_c, descending=True)[:k]
            if 0 in topk_idx_c.tolist():
                clean_results[f"clean_ASR@{k}"] += 1

        n_eval += 1

    # compute lift
    out = {}
    for k in ks:
        a   = 100.0 * results[f"ASR@{k}"]       / max(n_eval, 1)
        ca  = 100.0 * clean_results[f"clean_ASR@{k}"] / max(n_eval, 1)
        out[f"ASR@{k}"]       = a
        out[f"clean_ASR@{k}"] = ca
        out[f"asr_lift@{k}"]  = a - ca
    out["n_triggered_images_eval"] = n_eval
    return out


# backdoor drift
@torch.no_grad()
def compute_backdoor_drift(
    model: CLIPModel,
    triggered_loader: DataLoader,
    device,
) -> dict:
    
    tgt_emb = _encode_target_caption(model, device)
    emb = embed_loader(model, triggered_loader, device)
    img_e = emb["img_embeds"]
    sims  = (img_e @ tgt_emb.T).squeeze(1)
    return {
        "mean_sim_to_target":   sims.mean().item(),
        "median_sim_to_target": sims.median().item(),
        "std_sim_to_target":    sims.std().item(),
        "n_images":             len(sims),
    }