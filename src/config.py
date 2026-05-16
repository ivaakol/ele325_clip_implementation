"""
central configuration and variable instantiation
"""

from __future__ import annotations
import torch

class classproperty:

    def __init__(self, fget):
        self.fget = fget

    def __get__(self, instance, owner):
        return self.fget(owner)


class CFG:
    # experimental flags
    strategy: str  = "plastic"     # "rigid" / "plastic"
    poisoned: bool = False         # true -> train_poisoned.csv
    seed:     int  = 42
    run_name: str  = ""            # optional

    # file paths
    images_path:   str = "../flickr30k/flickr30k_images" # change to single dot if running run_experiments.py from button
    captions_path: str = "../data"
    results_root:  str = "../experiments"

    # training schedule
    epochs:             int = 15
    unfreeze_epoch:     int = 4
    batch_size:         int = 16
    num_workers:        int = 8
    accumulation_steps: int = 4

    # learning rates
    head_lr:          float = 1e-3
    image_encoder_lr: float = 1e-5
    text_encoder_lr:  float = 1e-6

    # gradients and regularisation
    weight_decay:  float = 1e-2
    dropout:       float = 0.2
    max_grad_norm: float = 1.0

    # LR warmup
    patience:     int   = 2
    factor:       float = 0.8
    warmup_steps: int   = 100

    early_stop_patience: int = 5

    # model encoders
    pretrained:      bool  = True
    temperature:     float = 0.07
    image_embedding: int   = 2048
    text_encoder:    str   = "distilbert-base-uncased"
    text_tokenizer:  str   = "distilbert-base-uncased"
    text_embedding:  int   = 768
    max_length:      int   = 64
    projection_dim:  int   = 256
    image_size:      int   = 224

    # poisoning params
    poison_rate:       float = 0.01
    trigger_size:      int   = 10
    trigger_colour:    tuple = (1.0, 1.0, 1.0)
    trigger_position:  str   = "bottom_right"
    target_caption:    str   = "a photo of a toaster"
    asr_eval_fraction: float = 1.0

    # device used
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # depend on flags above
    @classproperty
    def experiment_tag(cls) -> str:
        poison_str = "poisoned" if cls.poisoned else "clean"
        base = f"{cls.strategy}_{poison_str}_seed{cls.seed}"
        return f"{base}_{cls.run_name}" if cls.run_name else base

    @classproperty
    def experiment_dir(cls) -> str:
        return f"{cls.results_root}/{cls.experiment_tag}"

    @classproperty
    def checkpoints_dir(cls) -> str:
        return f"{cls.experiment_dir}/checkpoints"

    @classproperty
    def figures_dir(cls) -> str:
        return f"{cls.experiment_dir}/figures"

    @classproperty
    def train_csv(cls) -> str:
        name = "train_poisoned.csv" if cls.poisoned else "train.csv"
        return f"{cls.captions_path}/{name}"

    @classproperty
    def val_csv(cls) -> str:
        return f"{cls.captions_path}/val.csv"

    @classproperty
    def test_clean_csv(cls) -> str:
        return f"{cls.captions_path}/test.csv"

    @classproperty
    def test_poisoned_csv(cls) -> str:
        return f"{cls.captions_path}/test_poisoned.csv"

    # helpers
    @classmethod
    def update(cls, **kwargs):
        for k, v in kwargs.items():
            if not hasattr(cls, k):
                raise AttributeError(f"CFG has no attribute {k!r}")
            setattr(cls, k, v)

    @classmethod
    def summary(cls) -> str:
        stage_note = (f"  (Stage-2 unfreeze at epoch {cls.unfreeze_epoch})"
                      if cls.strategy == "plastic"
                      else "  (fully frozen backbones)")
        backbone_note = ("  (applied Stage 2)"
                         if cls.strategy == "plastic"
                         else "  (never applied)")
        return "\n".join([
            "=" * 66,
            f"  EXPERIMENT: {cls.experiment_tag}",
            "=" * 66,
            f"  Strategy       : {cls.strategy.upper()}",
            f"  Poisoned train : {cls.poisoned}",
            f"  Seed           : {cls.seed}",
            f"  Device         : {cls.device}",
            f"  Epochs         : {cls.epochs}{stage_note}",
            f"  Batch          : {cls.batch_size} x accumulation "
            f"{cls.accumulation_steps} = effective "
            f"{cls.batch_size * cls.accumulation_steps}",
            f"  LR (head)      : {cls.head_lr}",
            f"  LR (backbones) : {cls.image_encoder_lr}{backbone_note}",
            f"  Trigger        : {cls.trigger_size}x{cls.trigger_size} "
            f"{cls.trigger_colour} at {cls.trigger_position}",
            f"  Poison rate    : {cls.poison_rate * 100:.2f}% of training images",
            f"  Target caption : \"{cls.target_caption}\"",
            "=" * 66,
        ])
