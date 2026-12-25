# ModernMiniLLM Latent Graph-Routing Experiment

Exploratory Colab notebook testing `ModernMiniLLM` (RMSNorm, RoPE, Grouped-Query Attention, SwiGLU) on synthetic 8-node graph reachability (`2,000` train / `300` val) across three training modes: `direct`, `cot`, and `latent` (`n_latent = 3`).

## Contents
- `LLM_notebook.ipynb` — Dataset generation, `ModernMiniLLM` definition, 3-way training loop, and Step 4 causal tests.
- `checkpoints/modern_mini_llm_direct.pt`
- `checkpoints/modern_mini_llm_cot.pt`
- `checkpoints/modern_mini_llm_latent.pt`

## 3-Way Training Summary (2,000 steps)
| Mode | Final `train_loss` | Final `val_loss` | Peak `val_acc` | Final `val_acc` |
|---|---:|---:|---:|---:|
| `direct` | 0.0506 | 2.4569 | 0.633 | 0.567 |
| `cot` | 0.0111 | 1.8835 | 0.457 | 0.360 |
| `latent` | 0.0017 | 2.2930 | 0.680 | 0.620 |

## Step 4 Causal Checks (`modern_mini_llm_latent.pt`)
- **Chain deletion (necessity):** Sweeping `n_latent` from `3` to `0` drops `val_acc` from `0.620` to `0.230` (`0.500` at `n_latent=1`, `0.623` at `n_latent=2`). Zeroing `h_last` while keeping `n_latent=3` length yields `0.517`.
- **Donor replacement (causal steering):** Patching all 3 donor latent slots across 300 opposing pairs produces a `0.740` flip rate and `0.653` donor-prediction agreement (vs. `0.083` baseline). Patching `slot 2` alone accounts for most of it (`0.713` flip rate, `0.627` donor-prediction agreement).
- **Linear probe (readability):** Final-answer validation accuracy rises across slots `0.517` (`slot 0`) → `0.583` (`slot 1`) → `0.643` (`slot 2`) vs. `0.170` majority baseline; first-hop accuracy remains near `0.187–0.210` (vs. `0.157` majority).

## Caveats & Limitations
- **Overfitting:** All three modes memorized the static 2,000-sample training split (`train_loss` near zero while `val_loss` climbed).
- **CoT evaluation:** `evaluate_mode` scores `cot` using a teacher-forced last-token check rather than full autoregressive rollout accuracy.
- **Controls not yet run:** Shuffled-label and random-vector controls for the probes/patching were skipped in this snapshot.