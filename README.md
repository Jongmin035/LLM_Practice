# ModernMiniLLM

A minimal, from-scratch PyTorch implementation of a modern decoder-only Transformer language model, built to study core LLM architectural primitives (`RMSNorm`, `RoPE`, `GQA`, and `SwiGLU`) and autoregressive sequence learning on a synthetic character-reversal task.

## Overview

Rather than relying on high-level Transformer wrappers, this repository builds every core layer explicitly in PyTorch and validates tensor shapes, causal masking, and gradient flow step by step. The model is trained on a deterministic alphanumeric string-reversal task (`<12-char-input>><12-char-reversed>......`) to verify end-to-end learning and greedy autoregressive generation.

## Architecture

- **Token Embeddings (`nn.Embedding`):** Maps a 39-character vocabulary (`a-z`, `0-9`, `>`, `.`, `_`) into `d_model = 64` vectors with no learned absolute positional embeddings.
- **Pre-Norm Residual Blocks (`ModernBlock` × 4):** Applies `RMSNorm` before both attention and feed-forward sub-layers (`x = x + sublayer(norm(x))`).
- **Rotary Position Embeddings (`RoPE`):** Precomputes `cos` and `sin` frequency tables as registered model buffers and rotates 2D coordinate pairs in `Q` and `K` across positions without adding trainable parameters.
- **Grouped-Query Attention (`GroupedQueryAttention`):** Uses `n_head = 4` query heads sharing `n_kv_head = 2` key/value heads (`head_dim = 16`) via `repeat_interleave`, scaled dot-product attention (`1 / sqrt(head_dim)`), and a lower-triangular causal mask.
- **SwiGLU Feed-Forward Network (`SwiGLU`):** Gated MLP (`F.silu(w_gate(x)) * w_up(x)`) with `hidden_dim = 176` (`~8/3 * d_model`) and bias-free linear projections.
- **Output Head:** Final `RMSNorm` followed by a bias-free linear projection to vocabulary logits and cross-entropy loss.

### Model Configuration

| Hyperparameter | Value |
|---|---|
| `vocab_size` | `39` |
| `n_embd` (`d_model`) | `64` |
| `n_layer` | `4` |
| `n_head` | `4` |
| `n_kv_head` | `2` |
| `head_dim` | `16` |
| `ffn_hidden` | `176` |
| `block_size` | `32` |
| `batch_size` | `64` |
| `seq_length` | `12` |

## Training Results & Observations

Trained with `AdamW` (`lr = 3e-3`) for 1,000 steps on batches of 12-character alphanumeric reversal sequences:

```text
Step   0 | Loss: 4.0183 | Test '9x7w5t3r1p0m>' -> '9x7w5t3r1p0m>dtr61h>eya2v09m>dtr612v09'
Step 200 | Loss: 1.3943 | Test '9x7w5t3r1p0m>' -> '9x7w5t3r1p0m>m0p1r3t5w7x9.............'
Step 400 | Loss: 1.3184 | Test '9x7w5t3r1p0m>' -> '9x7w5t3r1p0m>m0p1r3t5w7x9.............'
Step 600 | Loss: 1.3196 | Test '9x7w5t3r1p0m>' -> '9x7w5t3r1p0m>m0p1r3t5w7x9.............'
Step 800 | Loss: 1.3187 | Test '9x7w5t3r1p0m>' -> '9x7w5t3r1p0m>m0p1r3t5w7x9.............'
Step 1000 | Loss: 1.3178 | Test '9x7w5t3r1p0m>' -> '9x7w5t3r1p0m>m0p1r3t5w7x9.............'