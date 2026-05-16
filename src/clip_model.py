"""
CLIP model initialisation with symmetric InfoNCE loss
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CFG
from modules import ImageEncoder, TextEncoder, ProjectionHead


class CLIPModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.image_encoder    = ImageEncoder()
        self.text_encoder     = TextEncoder()
        self.image_projection = ProjectionHead(CFG.image_embedding)
        self.text_projection  = ProjectionHead(CFG.text_embedding)

        # initialised at log(0.07)
        self.log_temperature = nn.Parameter(
            torch.tensor(CFG.temperature).log()
        )

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(min=0.04, max=0.5)

    # inference helpers
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Return L2-normalised image embeddings."""
        feats = self.image_encoder(images)
        embed = self.image_projection(feats)
        return F.normalize(embed, dim=-1)

    def encode_text(self, input_ids, attention_mask) -> torch.Tensor:
        """Return L2-normalised text embeddings."""
        feats = self.text_encoder(input_ids, attention_mask)
        embed = self.text_projection(feats)
        return F.normalize(embed, dim=-1)

    # forward training pass
    def forward(self, batch: dict) -> dict:
        image_embeddings = self.encode_image(batch["image"])
        text_embeddings  = self.encode_text(
            batch["input_ids"], batch["attention_mask"]
        )
        logits = (image_embeddings @ text_embeddings.T) / self.temperature
        targets = torch.arange(logits.shape[0], device=logits.device)
        loss = (F.cross_entropy(logits, targets) +
                F.cross_entropy(logits.T, targets)) / 2.0
        return {
            "loss":             loss,
            "image_embeddings": image_embeddings,
            "text_embeddings":  text_embeddings,
        }

    # parameter counting
    def count_trainable_parameters(self) -> dict:
        def n(m):
            return sum(p.numel() for p in m.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.parameters())
        trainable    = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "image_encoder":    n(self.image_encoder),
            "text_encoder":     n(self.text_encoder),
            "image_projection": n(self.image_projection),
            "text_projection":  n(self.text_projection),
            "temperature":      1 if self.log_temperature.requires_grad else 0,
            "trainable_total":  trainable,
            "all_total":        total_params,
            "trainable_pct":    100.0 * trainable / max(total_params, 1),
        }
