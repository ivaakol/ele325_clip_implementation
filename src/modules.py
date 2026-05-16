"""
backbones and projection heads
"""
from __future__ import annotations
import torch.nn as nn
from torchvision import models
from transformers import DistilBertModel

from config import CFG

# resnet initialisation
class ImageEncoder(nn.Module):

    def __init__(self):
        super().__init__()
        self.model = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V1 if CFG.pretrained else None
        )
        self.model.fc = nn.Identity()

    def forward(self, x):
        return self.model(x)    # (B, 2048)


# distilbert initialisation
class TextEncoder(nn.Module):

    def __init__(self):
        super().__init__()
        if CFG.pretrained:
            self.model = DistilBertModel.from_pretrained(CFG.text_encoder)
        else:
            from transformers import DistilBertConfig
            self.model = DistilBertModel(DistilBertConfig())
        self.target_token_idx = 0    # [CLS]

    def forward(self, input_ids, attention_mask):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out.last_hidden_state[:, self.target_token_idx, :]    # (B, 768)

# projection head development
class ProjectionHead(nn.Module):

    def __init__(self, embedding_dim: int):
        super().__init__()
        self.projection = nn.Linear(embedding_dim, CFG.projection_dim)
        self.gelu       = nn.GELU()
        self.fc         = nn.Linear(CFG.projection_dim, CFG.projection_dim)
        self.dropout    = nn.Dropout(CFG.dropout)
        self.layer_norm = nn.LayerNorm(CFG.projection_dim)

    def forward(self, x):
        projected = self.projection(x)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected      # residual
        x = self.layer_norm(x)
        return x               # (B, 256)
