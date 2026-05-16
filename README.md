# ele325_clip_implementation
# Freezing Strategies and Backdoor Vulnerability in Fine-Tuned CLIP

Companion code for a BEng dissertation (University of Sheffield, ELE325, 2026).

A controlled 2 × 2 study of how fine-tuning strategy affects a CLIP-style image–text retrieval model's vulnerability to a simple data-poisoning backdoor.

- **Strategy** — *rigid* (linear-probe projection heads only) vs *plastic* (LP-FT: heads, then both backbones unfrozen at differential learning rates).
- **Data** — *clean* vs *poisoned* (1 % of training images carry a 10 × 10 white patch paired with the target caption `"a photo of a toaster"`).
- **Seeds** — `{42, 1337, 2024}`. 12 runs total.

Headline result: plastic-poisoned reaches **83.5 ± 10.8 %** ASR@1; rigid-poisoned reaches **0.0 %**.

## Requirements
Python 3.11, PyTorch 2.3+ with CUDA, ≥ 8 GB VRAM. Flickr30k must be downloaded separately and placed per the paths in `config.py`.

pip install torch torchvision transformers pandas numpy opencv-python tqdm matplotlib


## Run
```bash
python 1_prepare_data.py                                    # clean + partition + poison
python sanity_check.py                                      # trigger-survival audit
python train.py --strategy plastic --poisoned --seed 42     # one cell
python run_experiments.py --seeds 42 1337 2024              # full sweep
python results.py                                           # aggregate to tables + figures
```
Outputs land in `./experiments/<strategy>_<clean|poisoned>_seed<N>/`.

## Layout
| File | Role |
| `config.py` | Every hyperparameter; `CFG.strategy` / `CFG.poisoned` / `CFG.seed` select the cell. |
| `1_prepare_data.py` | Dataset cleaning, 80/10/10 split, poisoned-CSV generation. |
| `trigger.py` | Backdoor trigger primitive. |
| `dataset.py` | Poisoning-aware Dataset; trigger injected post-augmentation, pre-normalisation. |
| `modules.py`, `clip_model.py` | Encoders, projection heads, symmetric InfoNCE. |
| `train.py` | Strategy- and poisoning-aware training entry point. |
| `evaluate.py` | Recall@K (utility) and ASR with clean-baseline lift (security). |
| `run_experiments.py` | Orchestrator for the full sweep. |
| `results.py` | Aggregates runs into the dissertation's tables and figures. |

