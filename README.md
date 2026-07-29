# FAREL — Frequency-Aware REconstruction for representation Learning

Reference implementation of **FAREL: Frequency-Aware Reconstruction for
Fine-grained Grapevine Representation Learning** (CVPR 2026 Workshops).

Gabriel A. Carneiro, Imanol G. Estepa, Thierry J. Aubry, António Cunha,
Joaquim J. Sousa, Bhalaji Nagarajan, Petia Radeva

FAREL is a reconstruction-based self-supervised pre-training framework that
improves fine-grained representation learning by jointly addressing the two
main drawbacks of MAE-style pretraining:

1. **Frequency bias / over-smoothing** — pixel reconstruction favours easy
   low-frequency content and neglects the *mid-frequency* structural cues
   (textures, edges, local morphology) that are discriminative for fine-grained
   tasks. FAREL adds a **patch-wise frequency importance module** (`Q`) that
   reweights the reconstruction loss toward informative mid-frequency patches,
   using a *local* 2D-FFT that preserves the spatial–frequency correspondence a
   global transform would destroy.
2. **Dimensional collapse** — reconstruction-only objectives produce redundant,
   low-rank latent spaces. FAREL adds a **redundancy-reduction (RR)** objective
   that decorrelates feature dimensions without negative pairs or large batches.

This repository is a cleaned copy of the original research codebase, reduced to
the files required to pre-train and fine-tune FAREL.

## Method overview

FAREL uses a **siamese** architecture with a shared ViT encoder `E`, decoder
`D`, projector `g` and frequency scoring module `Q`:

![FAREL method diagram](assets/method_diagram.png)

1. Each image produces two masked views — a **weak** augmentation `s'` (favours
   reconstruction fidelity) and a **strong** augmentation `s''` (favours feature
   decorrelation).
2. `Q` scores each patch by running a **local per-patch 2D-FFT**, aggregating the
   magnitude spectrum over `K` log-spaced frequency bands weighted by learnable
   per-band weights (cosine-initialized to emphasize mid-frequencies), and
   min-max normalizing to a per-patch importance score `Ŝ ∈ [0,1]` (Eq. 1).
3. The decoder reconstructs the masked patches; the reconstruction loss of each
   branch is weighted per patch by `ω_n = (1 − α)(1) + α·ŝ_n` (Eq. 2), giving
   the two terms `L_weighted_rec¹`, `L_weighted_rec²`. `α = 0` recovers plain MAE.
4. The projected class tokens of the two branches drive the L2-normalized
   redundancy-reduction loss `L_rr` (RMS-normalized invariance + decorrelation,
   Eq. 3).
5. The full objective is (Eq. 4):

   ```
   L_FAREL = (L_weighted_rec¹ + L_weighted_rec²) + β · L_rr
   #  α = 0.3   |   λ = 0.5   |   β = 0.1   |   K = 5 learnable bins in [0.6, 1.2]
   ```

## Repository layout

```
main_pretrain.py      FAREL self-supervised pre-training entry point
engine_pretrain.py    FAREL training loop + optional kNN / effective-rank monitoring
models_mae.py         FAREL model, frequency scoring module Q, and RR head

main_finetune.py      Supervised fine-tuning / classification evaluation
engine_finetune.py    Fine-tuning train/eval loop
models_vit.py         Plain ViT used for fine-tuning
utils.py              Plotting / metric helpers used by fine-tuning

util/
  misc.py             Distributed training, checkpointing, logging helpers
  pos_embed.py        2D sin-cos positional embeddings + interpolation
  lr_sched.py         Cosine LR schedule with warmup (pre-training)
  lr_decay.py         Layer-wise LR decay (fine-tuning)
  datasets.py         Dataset builders and the strong-augmentation GaussianBlur
  bt_sched.py         Optional decay schedules for the RR coefficient
```

The pre-training data is expected as a standard `ImageFolder`
(`<data_path>/train/<class>/*.jpg`).

## Models

FAREL model names (passed via `--model`):

- `farel_vit_base_patch16`  (ViT-B/16, default)
- `farel_vit_small_patch16` (ViT-S/16)
- `farel_vit_tiny_patch16`  (ViT-Ti/16)

## Installation

```bash
pip install -r requirements.txt
```

`timm==0.3.2` is the version the code was developed against.

## Pre-training

Single node, multi-GPU (adjust `--nproc_per_node` to your GPU count):

```bash
torchrun --nproc_per_node=4 main_pretrain.py \
    --model farel_vit_base_patch16 \
    --data_path /path/to/dataset \
    --output_dir ./output_dir \
    --log_dir ./output_dir \
    --batch_size 128 \
    --epochs 800 \
    --warmup_epochs 40 \
    --blr 1.5e-4 \
    --weight_decay 0.05 \
    --mask_ratio 0.75 \
    --freq_loss_alpha 0.3 \
    --freq_bins 5 \
    --projector 1024-1024-1024 \
    --lambd 0.5 \
    --bt_loss_coef 0.1
```

Key FAREL-specific arguments:

| Argument | Default | Description |
|---|---|---|
| `--freq_loss_alpha` | `0.3` | `α` — strength of the frequency-importance weighting, held fixed throughout training per Eq. 2 (`0` = plain MAE reconstruction) |
| `--freq_alpha_curriculum` / `--freq_alpha_fixed` (default) | fixed | opt-in only: ramp `α` up over training (see below) instead of the paper's fixed `--freq_loss_alpha` from epoch 0 |
| `--freq_curriculum_warmup_start` | `epochs/8` | (curriculum mode only) epoch at which `α` starts ramping up from `0` (`100` for an `--epochs 800` schedule) |
| `--freq_curriculum_warmup_end` / `--freq_curriculum_mid_end` | `120` / `200` | (curriculum mode only) remaining epoch boundaries of the `α` curriculum |
| `--freq_bins` | `5` | `K` — number of log-spaced frequency bands |
| `--freq_weights_learnable` / `--freq_fixed_weights` | learnable | learn the per-band weights, or keep the fixed cosine profile |
| `--freq_min_weight` / `--freq_max_weight` | `0.6` / `1.2` | bounds of the band weights |
| `--bt_loss_coef` | `0.1` | `β` — weight of the redundancy-reduction loss |
| `--lambd` | `0.5` | balance between invariance and decorrelation in `L_rr` |
| `--projector` | `1024-1024-1024` | projector MLP layer sizes |
| `--mask_ratio` / `--mask_ratio2` | `0.75` / same | masking ratio of the weak / strong branch |

Optional kNN monitoring during pre-training:

```bash
    --knn_eval --knn_k 5 --knn_dataset /path/to/labeled_dataset
```

This reports kNN accuracy/F1 and representation-quality diagnostics
(effective rank, alpha-ReQ) each epoch, and periodic UMAP plots.

## Fine-tuning / evaluation

Fine-tune a pre-trained encoder for classification:

```bash
torchrun --nproc_per_node=4 main_finetune.py \
    --model vit_base_patch16 \
    --finetune ./output_dir/checkpoint-best.pth \
    --data_path /path/to/classification_dataset \
    --output_dir ./finetune_dir \
    --nb_classes <N> \
    --batch_size 128 \
    --epochs 100 \
    --blr 5e-4
```

## Checkpoints

Pretrained encoder checkpoints under [`checkpoints/`]([checkpoints/](https://utad4-my.sharepoint.com/:f:/g/personal/gabrielc_utad_pt/IgCnHqXFtJ2dQbTcFC3v11d4AUO-vQxTYFxrPAeKsKvqUmA?e=afPjvM)):

| File | Method | Backbone | Notes |
|---|---|---|---|
| `farel.pth` | FAREL (this repo) | ViT-B/16 | Full training checkpoint (model + optimizer + AMP scaler + `args`), pretrained on iNaturalist for 800 epochs (`epoch=799`, i.e. the final checkpoint) with `mask_ratio=0.6`, `freq_loss_alpha=0.3`, `bt_loss_coef=0.1`, `freq_bins=5`, `freq_weights_learnable=True`. Load with `--checkpoint_encoder` or `main_finetune.py --finetune`. |
| `mae.pth` | MAE (baseline) | ViT-B/16 | Full training checkpoint (model + optimizer + scaler + `args`), same iNaturalist/800-epoch/`mask_ratio=0.6` setup as `farel.pth` but with `args.model=mae_vit_base_patch16` (frequency/RR args unset) — the plain-MAE baseline used for comparison. |
| `ijepa.pth` | I-JEPA (baseline) | ViT-B/16 | Full training checkpoint from the [official I-JEPA codebase](https://github.com/facebookresearch/ijepa) (`encoder`/`predictor`/`target_encoder`/`opt`/`scaler`, `epoch=799`, `batch_size=256`, `world_size=8`, `lr=8e-4`) — not directly loadable via this repo's `--checkpoint_encoder` (different checkpoint schema); use `ckpt['target_encoder']` (or `ckpt['encoder']`) to extract the ViT-B/16 encoder weights. |
| `cmae.pth` | CMAE (baseline) | ViT-B/16 | Encoder-only weights (`{'state_dict', 'author': 'CMAE'}`), from the [MMSelfSup](https://github.com/open-mmlab/mmselfsup)-style CMAE implementation — key names (`layers.N.*`, `patch_embed.projection.*`) differ from this repo's `timm`-based ViT and need remapping before use here. |
| `moco.pth` | MoCo-v3 (baseline) | ViT-B/16 | Encoder-only weights (`{'model': ...}`, no optimizer/training metadata), `timm`-compatible key names — used as a pre-training baseline for comparison. |

## Notes

- By default (`--freq_alpha_curriculum`, on unless `--freq_alpha_fixed` is passed)
  `α` follows the same curriculum used to produce the paper's checkpoints, matching
  the original training scripts: disabled (`α=0`) until epoch `--freq_curriculum_warmup_start`,
  ramped to `0.3·α_max` by `--freq_curriculum_warmup_end` (`120`), held there until
  `--freq_curriculum_mid_end` (`200`), then ramped to the full `--freq_loss_alpha`
  (`α_max`, ablated at `{0.1, 0.3, 0.5}`, best at `0.3`) by the end of training.
  `--freq_curriculum_warmup_start` itself defaults to `epochs/8` when not passed
  explicitly, which reproduces the original hardcoded value of `100` for the
  standard `--epochs 800` schedule, and scales proportionally for other run lengths.
  **On short runs (e.g. `--epochs 10` -> `warmup_start` defaults to `1`), the
  frequency module still barely turns on** since `--freq_curriculum_warmup_end`/
  `--freq_curriculum_mid_end` stay fixed at `120`/`200` unless you lower them too —
  pass `--freq_alpha_fixed` instead to apply `--freq_loss_alpha` at full strength
  from epoch 0 (also shifts when the learnable band weights in `Q` start receiving
  gradient, since they only affect the loss once `α > 0`).
- `Q` scores the full (unmasked) input image; the scores are then gathered for
  the masked patch positions when weighting the reconstruction loss.
- **The lowest- and highest-frequency band weights are, in practice, frozen at
  their cosine-profile initialization** — this is a side effect of how the bands
  are discretized on the patch-local FFT grid at `patch_size=16`, not an explicit
  design choice, and it reproduces unchanged from the original codebase:
  - The lowest band, `[0, 0.5/patch_size)`, contains **zero** achievable radial
    frequencies on a 16×16 patch grid (the minimum discrete radius is `≈0.047`,
    already past that edge), so its weight's gradient is exactly `0.0` every step
    — it never moves from its initial value.
  - The highest band's weight does receive gradient, but empirically it is
    5–6 orders of magnitude smaller than the interior bands' gradients (verified
    across multiple random batches), so under any realistic learning rate it is
    also effectively pinned at initialization.
  - Net effect: with the default `--freq_bins 5`, only the 3 interior bands
    actually learn during training; the 2 boundary bands stay fixed at `0.6`
    (their `_cosine_init` value at the extremes).

## Citation

```bibtex
@InProceedings{Carneiro_2026_CVPR,
    author    = {Carneiro, Gabriel A. and Estepa, Imanol G. and Aubry, Thierry J. and Cunha, Ant\'onio and Sousa, Joaquim J. and Nagarajan, Bhalaji and Radeva, Petia},
    title     = {Frequency-Aware Reconstruction for Fine-grained Grapevine Representation Learning},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    month     = {June},
    year      = {2026},
    pages     = {9682-9691}
}
```

## Acknowledgements

Built on top of the official [MAE](https://github.com/facebookresearch/mae)
codebase. The redundancy-reduction objective is inspired by
[Barlow Twins](https://github.com/facebookresearch/barlowtwins) and
[All4One](https://github.com/ImaGonEs/all4one).

The authors would like to acknowledge the Portuguese Foundation for Science
and Technology (FCT) for financial support through national funds to the
projects UIDB/04033/2020 ([https://doi.org/10.54499/UIDB/04033/2020](https://doi.org/10.54499/UIDB/04033/2020))
(accessed on 1 December 2024) as well as through Gabriel Carneiro's doctoral
scholarship (PRT/BD/154883/2023), and also the Vine & Wine Portugal Project,
co-financed by the RRP—Recovery and Resilience Plan and the European
NextGeneration EU Funds, within the scope of the Mobilizing Agendas for
Reindustrialization, under ref. C644866286-00000011.
This work was partially funded by the 2021-SGR-01094 (AGAUR), Icrea
Academia'2022 (Generalitat de Catalunya), EXPLORA-SCALE (AIA2025-163919-C51)
funded by MICIU/AEI/10.13039/501100011033, and IDEATE (PID2022-141566NB-I00)
funded by MICIU/AEI/10.13039/501100011033, and by ERDF/EU.
Imanol G. Estepa acknowledges the support of FPU Becas with code
FPU23/02822, Ministry of Universities, Spain.
B. Nagarajan acknowledges AI4S fellowship within the "Generación D"
initiative by Red.es, Ministerio para la Transformación Digital y de la
Función Pública, for talent attraction (C005/24-ED CV1), funded by
NextGenerationEU through PRTR.
The authors thankfully acknowledge EuroHPC Joint Undertaking
(EHPC-AIF-2025SC01-047) and Spanish Supercomputing Network (RES)
(IM-2025-1-0023, IM-2025-2-0045, IM-2025-3-0037) for awarding us access to
MareNostrum5 at BSC, Spain.
