import random
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. Hyperparameters & Synthetic Dataset
# ==========================================
torch.manual_seed(1234)
random.seed(4321)
device = "cuda" if torch.cuda.is_available() else "cpu"

# Vocabulary: lowercase letters + '>' (separator) + '.' (end token) + '_' (pad)
chars = list("abcdefghijklmnopqrstuvwxyz>._")
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(ids):
    return "".join(itos[i] for i in ids)

def make_batch(batch_size=64, seq_len=5):
    """Creates batches like 'qwert>trewq.' padded to fixed length."""
    inputs, targets = [], []
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    for _ in range(batch_size):
        word = "".join(random.choices(alphabet, k=seq_len))
        full_str = f"{word}>{word[::-1]}."  # e.g., 'abcde>edcba.' (length 12)
        ids = encode(full_str)
        inputs.append(ids[:-1])   # 'abcde>edcba'
        targets.append(ids[1:])   # 'bcde>edcba.'
    return torch.tensor(inputs, device=device), torch.tensor(targets, device=device)

# Model dimensions (kept small so you can inspect shapes easily)
n_embd = 64
n_head = 4
n_kv_head = 2
head_dim = n_embd // n_head  # 16
ffn_hidden = 176
n_layer = 2
block_size = 32


# ==========================================
# 2. Modern LLM Building Blocks
# ==========================================
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


def precompute_rope_freqs(head_dim, max_seq_len, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    # x: (B, heads, T, head_dim)
    T = x.shape[2]
    cos = cos[:T].unsqueeze(0).unsqueeze(0)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return torch.stack([out0, out1], dim=-1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(n_embd, n_head * head_dim, bias=False)
        self.k_proj = nn.Linear(n_embd, n_kv_head * head_dim, bias=False)
        self.v_proj = nn.Linear(n_embd, n_kv_head * head_dim, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x, cos, sin, debug=False):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, n_head, head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, n_kv_head, head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, n_kv_head, head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Repeat K and V heads to match Q heads
        n_rep = n_head // n_kv_head
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)

        wei = (q @ k.transpose(-2, -1)) * (head_dim ** -0.5)
        mask = torch.tril(torch.ones(T, T, device=x.device))
        wei = wei.masked_fill(mask == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)

        if debug:
            print(f"  [Attn] Q shape: {tuple(q.shape)}, K (expanded) shape: {tuple(k.shape)}")
            print(f"  [Attn] Attention matrix (wei) shape: {tuple(wei.shape)}")

        out = (wei @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_gate = nn.Linear(n_embd, ffn_hidden, bias=False)
        self.w_up = nn.Linear(n_embd, ffn_hidden, bias=False)
        self.w_down = nn.Linear(ffn_hidden, n_embd, bias=False)

    def forward(self, x, debug=False):
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        if debug:
            print(f"  [SwiGLU] Expanded gated shape: {tuple(gated.shape)} -> back to {tuple(x.shape)}")
        return self.w_down(gated)


class ModernBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = RMSNorm(n_embd)
        self.attn = GroupedQueryAttention()
        self.norm2 = RMSNorm(n_embd)
        self.ffn = SwiGLU()

    def forward(self, x, cos, sin, debug=False):
        x = x + self.attn(self.norm1(x), cos, sin, debug=debug)
        x = x + self.ffn(self.norm2(x), debug=debug)
        return x


class ModernMiniLLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList([ModernBlock() for _ in range(n_layer)])
        self.norm_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        cos, sin = precompute_rope_freqs(head_dim, block_size)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, idx, targets=None, debug=False):
        x = self.tok_emb(idx)
        if debug:
            print(f"[Input] Token IDs shape: {tuple(idx.shape)} -> Embeddings shape: {tuple(x.shape)}")

        for i, block in enumerate(self.blocks):
            if debug:
                print(f"--- Block {i} ---")
            x = block(x, self.cos, self.sin, debug=debug)

        logits = self.lm_head(self.norm_f(x))
        if debug:
            print(f"[Output] Final logits shape: {tuple(logits.shape)}")

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, prompt_str, max_new_tokens=6):
        self.eval()
        idx = torch.tensor([encode(prompt_str)], device=device)
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])
            next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            idx = torch.cat([idx, next_id], dim=1)
        self.train()
        return decode(idx[0].tolist())


# ==========================================
# 3. Inspect Shapes & Train the Model
# ==========================================
model = ModernMiniLLM().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

print("=== One Forward Pass Tensor Shape Trace ===")
sample_x, sample_y = make_batch(batch_size=2, seq_len=5)
model(sample_x, sample_y, debug=True)

word = "forest"

print(f"\n=== Training on String Reversal (e.g., '{word}>' -> '{word[::-1]}.') ===")
for step in range(801):
    xb, yb = make_batch(batch_size=64, seq_len=5)
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % 200 == 0:
        test_out = model.generate(f"{word}>", max_new_tokens=6)
        print(f"Step {step:3d} | Loss: {loss.item():.4f} | Test '{word}>' -> '{test_out}'")