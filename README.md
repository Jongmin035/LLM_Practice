# ModernMiniLLM & Local Inference Benchmark

A two-part repository exploring modern decoder-only Transformer mechanics from scratch in PyTorch alongside local LLM serving and concurrency benchmarking using `llama.cpp` (`llama serve`).

## Overview

1. **Part 1 — `ModernMiniLLM` (From-Scratch PyTorch Architecture):** Builds core OLMo 3–inspired decoder-only Transformer primitives explicitly (`RMSNorm` with reordered post-sublayer placement, layerwise `QK-Norm`, `RoPE`, `GQA`, `SwiGLU`, and hybrid 3:1 sliding-window + global causal attention) without high-level model wrappers, validating tensor shapes, receptive-field masking, and autoregressive sequence generation on a deterministic alphanumeric character-reversal task.
2. **Part 2 — Local Inference Serving & Concurrency Benchmark (`llama.cpp`):** Serves a quantized `Qwen3.5-0.8B` (`GGUF`) model via `llama.cpp`'s OpenAI-compatible HTTP server (`llama serve`) and benchmarks Time-to-First-Token (TTFT) and token throughput under concurrent streaming load (`asyncio` + `openai`) across different parallel slot counts (`-np`).

---

## Part 1: `ModernMiniLLM` Architecture

- **Token Embeddings (`nn.Embedding`):** Maps a 39-character vocabulary (`a-z`, `0-9`, `>`, `.`, `_`) into `d_model = 64` vectors with no learned absolute positional embeddings.
- **Reordered Post-Sublayer Norm Blocks (`ModernBlock` x 4):** Following OLMo 3's `ReorderedNormTransformerBlock`, applies `RMSNorm` to the *output* of each attention and feed-forward sub-layer prior to residual addition (`x = x + norm(sublayer(x))`) to control residual stream magnitude across depth.
- **Grouped-Query Attention with Layerwise QK-Norm (`GroupedQueryAttention`):** Uses `n_head = 4` query heads sharing `n_kv_head = 2` key/value heads (`head_dim = 16`) via `repeat_interleave`, applying layerwise `RMSNorm` across flattened `Q` (`n_head * head_dim`) and `K` (`n_kv_head * head_dim`) projections **before** head reshaping and `RoPE` rotation.
- **Hybrid 3:1 Sliding-Window & Global Causal Attention:** Interleaves 3 local sliding-window attention layers (`window_size = 8`, attending to `[i - 7, i]`) with 1 full-context causal layer (`window_pattern = [8, 8, 8, -1]`) so local layers bound attention span while the global layer bridges full-sequence dependencies.
- **Rotary Position Embeddings (`RoPE`):** Precomputes `cos` and `sin` frequency tables as registered model buffers (`register_buffer`) and rotates 2D coordinate pairs in normalized `Q` and `K` across positions.
- **SwiGLU Feed-Forward Network (`SwiGLU`):** Gated MLP (`F.silu(w_gate(x)) * w_up(x)`) with `hidden_dim = 176` (`~8/3 * d_model`) and bias-free linear projections.
- **Output Head & Checkpointing:** Final `RMSNorm` followed by a bias-free linear projection to vocabulary logits, cross-entropy loss, and `torch.save` checkpoint serialization (including `window_pattern` config).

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
| `window_pattern` | `[8, 8, 8, -1]` |
| `batch_size` | `64` |
| `seq_length` | `12` |

### Training Results & Observations

Trained with `AdamW` (`lr = 3e-3`) for 1,000 steps on batches of 12-character alphanumeric reversal sequences:

```text
Step   0 | Loss: 4.0183 | Test '9x7w5t3r1p0m>' -> '9x7w5t3r1p0m>dtr61h>eya2v09m>dtr612v09'
Step 200 | Loss: 1.3943 | Test '9x7w5t3r1p0m>' -> '9x7w5t3r1p0m>m0p1r3t5w7x9.............'
Step 400 | Loss: 1.3184 | Test '9x7w5t3r1p0m>' -> '9x7w5t3r1p0m>m0p1r3t5w7x9.............'
Step 600 | Loss: 1.3196 | Test '9x7w5t3r1p0m>' -> '9x7w5t3r1p0m>m0p1r3t5w7x9.............'
Step 800 | Loss: 1.3187 | Test '9x7w5t3r1p0m>' -> '9x7w5t3r1p0m>m0p1r3t5w7x9.............'
Step 1000 | Loss: 1.3178 | Test '9x7w5t3r1p0m>' -> '9x7w5t3r1p0m>m0p1r3t5w7x9.............'
```

- **Loss plateau around `~1.318`:** Cross-entropy averages across all `T = 30` sequence positions. While the reversed suffix (`m0p1r3t5w7x9`) and trailing `.` tokens become deterministic by Step 200, the initial 12-character input prefix consists of independent random characters whose irreducible entropy holds batch-average loss above zero.
- **Buffer lifecycle:** Moving precomputed `RoPE` `cos` and `sin` tables into `register_buffer` inside `ModernMiniLLM.__init__` avoids recomputing trigonometric tables on every forward pass while keeping device transfers and `state_dict` serialization automatic.
- **Sliding-window vs. global layer ablation:** With `window_pattern = [8, 8, 8, -1]` (3 local window layers + 1 global layer), the model solves the 12-character reversal (`T = 30` tokens) cleanly; restricting all 4 layers to local windows (`[8, 8, 8, 8]`) degrades predictions on the later reversed characters that depend on the earliest input tokens, demonstrating why OLMo 3 interleaves periodic global attention layers.

---

## Part 2: `llama.cpp` (`llama serve`) Inference Benchmark

### Setup & Methodology

- **Engine & Runtime:** `llama.cpp` (`llama serve` build 13219, Windows x86_64 CPU, `-c 4096 -t 4`)
- **Model:** `ggml-org/Qwen3.5-0.8B-GGUF` (quantized GGUF served over `http://127.0.0.1:8080/v1`)
- **Client Workload:** Asynchronous streaming requests (`benchmark_client.py` using `asyncio` and `openai.AsyncOpenAI` with `max_tokens=80`, `temperature=0.2`, `stream=True`), capturing both `reasoning_content` and `content` deltas to measure Time-to-First-Token (TTFT) and aggregate generation throughput.

### Results: Parallel Slots (`-np 4` vs. `-np 1`)

| Server Slots (`-np`) | Concurrency | Wall Time (s) | Avg TTFT (s) | Max TTFT (s) | Aggregate Rate (tok/s) |
|---|---:|---:|---:|---:|---:|
| **`-np 4`** | 1 | 9.00 | 2.43 | 2.43 | 8.9 |
| **`-np 4`** | 4 | 12.37 | 1.83 | 2.05 | 25.9 |
| **`-np 4`** | 8 | 23.03 | 6.28 | 12.10 | 27.8 |
| **`-np 1`** | 1 | 8.74 | 2.41 | 2.41 | 9.1 |
| **`-np 1`** | 4 | 28.61 | 10.77 | 21.37 | 11.2 |
| **`-np 1`** | 8 | 58.62 | 25.71 | 51.47 | 10.9 |

### Key Takeaways & Debugging Notes

- **Parallel slot scaling (`-np 4` vs. `-np 1`):** Allowing 4 concurrent KV-cache slots (`-np 4`) scaled aggregate throughput nearly 3x from `8.9 tok/s` (concurrency `1`) to `25.9 tok/s` (concurrency `4`) without queueing penalties, whereas serializing requests (`-np 1`) forced requests into a queue and drove `Max TTFT` up to `51.47s` at concurrency `8`.
- **Throughput saturation vs. queue tail latency:** Beyond 4 concurrent requests on `-np 4`, aggregate CPU throughput plateaued around `~27.8 tok/s`, while `Max TTFT` rose from `2.05s` to `12.10s` as excess requests waited for free slots.
- **Reasoning-stream parsing:** Because `Qwen3.5-0.8B` emits initial thinking tokens in `delta.reasoning_content` before `delta.content`, measuring TTFT and stream rate requires reading both fields rather than `delta.content` alone.

---

## Project Structure

```text
LLM_Practice/
|-- mini_llm_lab.py       # From-scratch PyTorch Transformer, training loop, and checkpoint save
|-- benchmark_client.py   # Async OpenAI-compatible streaming client for TTFT & throughput tests
|-- requirements.txt      # torch, openai
|-- .gitignore            # Excludes *.pt checkpoints and __pycache__/
`-- README.md
```

## Quickstart

### 1. Run `ModernMiniLLM` Training

```bash
pip install -r requirements.txt
python Practice/mini_llm_lab.py
```

### 2. Run `llama.cpp` Server & Benchmark

Start `llama serve` in Terminal 1:

```bash
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF --port 8080 -c 4096 -np 4 -t 4
```

Run the benchmark client in Terminal 2:

```bash
python benchmark_client.py
```