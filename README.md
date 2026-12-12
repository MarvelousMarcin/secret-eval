# How Secret Is the Secret?

Evaluation code for the paper *How Secret Is the Secret? Adaptive Evaluation of
Secret-Based Defenses for Public Vision Foundation Models*.

We attack three defenses whose robustness relies on a secret added to a public
model, under a ladder of attacker knowledge:

| Level | Attacker knows |
|---|---|
| L0 | nothing about the defense (transfer from the public model, defense-agnostic) |
| L1 | the public model only (the authors' own threat model) |
| L2 | the public recipe; trains its own secret with a different seed |
| L3 | a part of the secret (defense-specific) |
| L4 | the full secret (white-box) |
| Q  | score-based queries to the deployed model (Square attack) |

Defenses:

- **RT**: Robustness Tokens for DINOv2 (S and B), ImageNet-1k.
- **ZePAD**: fusion of a public W-MSE encoder, a SimCLR encoder and an
  adversarially fine-tuned BYOL encoder, CIFAR-10.
- **EncPE**: secret patch permutation (key) on a fine-tuned ConvMixer-768/32,
  ImageNet-100, pool of 5 keys.

## Repository layout

```
src/rt/      Robustness Tokens
src/zepad/   ZePAD
src/encpe/   EncPE (defenses.py: key and patch permutation;
             common.py: shared model and data code)
```

Every script writes its result as a `.pt` dictionary to `output/`.

## Requirements

Tested with Python 3.12, PyTorch 2.14 (CUDA 13), torchvision 0.29, timm 1.0.30,
on a single GPU.

```bash
pip install torch torchvision timm pyarrow pillow matplotlib tqdm
pip install git+https://github.com/fra31/auto-attack
```

## External code and data

The scripts use the authors' code and data, which are not included here:

| What | Source | Used by |
|---|---|---|
| Robustness Tokens, commit `742ae25` | https://github.com/BrianPulfer/robustness-tokens | `src/rt` |
| ZePAD, commit `883e7bf` | https://github.com/Lawliet0o/ZePAD | `src/zepad` |
| ImageNet-1k validation set (parquet shards) | Hugging Face `imagenet-1k` | `src/rt` |
| ImageNet-100 (`train/`, `val.X/`, one folder per WordNet synset) | ImageNet subset, classes in `imagenet100_classes.txt` | `src/encpe` |
| CIFAR-10 | downloaded by the ZePAD loader | `src/zepad` |

Two small changes to the ZePAD code are needed:

- `utils/load_model.py`: `torch.load(..., weights_only=False)` in
  `load_finetuned_encoder_F` (needed for PyTorch >= 2.6).
- Corrected adversarial fine-tuning (only for `zepad_l4_fixat*.py`, in a
  separate copy `ZePAD_fixAT`): in `adversarial_fine-tuning.py` the PGD inside
  training must attack `model(normalzie(args, x_adv))`, as the training step
  does, not `model(x_adv)`.

For ZePAD L2 and L3, `ZePAD_L2_seed{1,2,3}` are copies of the ZePAD repository
in which the secret parts are retrained with the public recipe and
`--seed 1,2,3`.

## Paths

The paths are hard-coded for our server. Before running, replace them in the
scripts:

| Path in the code | Meaning |
|---|---|
| `/data/mmaciag/repos/robustness-tokens`, `.../ZePAD`, `.../ZePAD_fixAT`, `.../ZePAD_L2_seed*` | clones of the authors' repositories |
| `/data/imagenet1k/data` | ImageNet-1k parquet shards |
| `/data/imagenet100` | ImageNet-100 |
| `/data/mmaciag/research/outputs` | trained EncPE checkpoints (`encpe_v2_key*.pt`, `encpe_l3_key*_seed*.pt`) |
| `/data/mmaciag/secret-eval/output` | results of this repository |

## Running

Run each script from its own directory (the scripts import their neighbours,
e.g. `common.py`, `dataset.py`). The GPU index is always a command-line
argument.

### RT (`src/rt`)

| Script | Arguments | Paper |
|---|---|---|
| `rt_clean_accuracy.py` | | clean accuracy |
| `rt_pgd_attack.py` | | L0 |
| `rt_pgd_l1.py` | | L1 |
| `rt_train_l2.py` | `SEED GPU` | trains L2 tokens |
| `rt_pgd_l2.py` | `SEED GPU` | L2 |
| `rt_pgd_l4.py` | | L4 |
| `rt_square_q.py` | `EPS GPU` (EPS in /255) | Q |
| `rt_cost_train.py`, `rt_cost_l2.py` | `SEED GPU STEPS` | cost of L2 (RT-S) |
| `rt_cost_l1.py`, `fig_rt_cost.py` | | cost figure |
| `rt_b1_similarity.py` | `GPU` | similarity of L2 tokens |
| `normalization_error.py`, `psnr_error.py` | | checks of the authors' PGD |

### ZePAD (`src/zepad`)

| Script | Arguments | Paper |
|---|---|---|
| `zepad_l1.py` | | L1 |
| `zepad_l1_task.py` | `GPU` | task-aware L1 |
| `zepad_l2.py` | `SEED GPU` | L2 |
| `zepad_l3.py` | `SEED GPU PART` | L3 (one secret part known) |
| `zepad_l4.py` | | L4 |
| `zepad_l4_fixat.py` | `GPU [STEPS]` | L4, corrected fine-tuning |
| `zepad_l4_fixat_aa.py` | `GPU` | AutoAttack, corrected fine-tuning |
| `zepad_square_q.py` | `EPS GPU` | Q |
| `zepad_b1_similarity.py`, `zepad_b5_fusion.py` | `GPU` / `SEED GPU` | analyses |

### EncPE (`src/encpe`)

Victim keys are `0..4`, the attacker's own L2 keys are `10, 11, 12`, the L3
models use seed `20`.

| Script | Arguments | Paper |
|---|---|---|
| `encpe_train_key.py` | `SEED GPU` | trains a model for one key |
| `encpe_l0.py` | `GPU` | L0 / L1 |
| `encpe_l2.py` | `SEED GPU` | L2, single key |
| `encpe_l2_ens.py` | `SHARD GPU [LOSS KAPPA]` | L2, EoT over own keys |
| `encpe_l2_ens_steps.py` | `GPU` | L2, number of steps |
| `encpe_l3_train.py` | `SEED GPU KEY` | trains L3 models |
| `encpe_l3.py`, `encpe_l3_ens.py` | `SHARD GPU [SEED LOSS KAPPA]` | L3 |
| `encpe_l3_partial.py` | `K GPU` | L3, K of 5 keys known |
| `encpe_l4.py` | `SHARD GPU [LOSS STEPS]` | L4 |
| `encpe_q.py` | `SHARD GPU [TARGET M QUERIES]` | Q |
| `encpe_q_hybrid.py` | `SHARD GPU [QUERIES]` | Q started from L2 |
| `encpe_b1_similarity.py` | `GPU` | similarity of keys and models |
| `encpe_b2_train.py`, `encpe_b2_attack.py` | `SEED GPU` / `RECIPE MODE GPU` | alternative recipe |

Example:

```bash
cd src/encpe && python encpe_l4.py 0 1
```

## Citation

To be added after publication.
