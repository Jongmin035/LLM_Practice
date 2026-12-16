import random
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1234)
random.seed(21)
device = "cuda" if torch.cuda.is_available() else "cpu"

chars = list("abcdefghijklmnopqrstuvwxyz0123456789>._")
alnum = chars[:-3]
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(ids):
    return ''.join([itos[i] for i in ids])

def get_batch(batch_size=64, seq_length=12):
    inputs, targets = [], []
    for _ in range(batch_size):
        word = ''.join(random.choices(alnum, k=seq_length))
        full_str = f"{word}>{word[::-1]}......"
        ids = encode(full_str)
        inputs.append(ids[:-1])
        targets.append(ids[1:])
    return torch.tensor(inputs, device=device), torch.tensor(targets, device=device)

def precompute_rope_freqs(head_dim: int, max_seq_len: int, device: str = "cpu", theta: int = 10000) -> tuple[torch.Tensor, torch.Tensor]:
    pair_frequencies = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(max_seq_len, device=device)
    position_angles = torch.outer(positions, pair_frequencies)
    return (torch.cos(position_angles), torch.sin(position_angles))

def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.shape[2]
    cos = cos[:T, :].unsqueeze(0).unsqueeze(0)
    sin = sin[:T, :].unsqueeze(0).unsqueeze(0)
    x0, x1 = x[..., 0::2], x[..., 1::2]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return torch.stack((out0, out1), dim=-1).flatten(-2)


n_embd = 64
n_head = 4
n_kv_head = 2
block_size = 32
n_layer = 4
window_pattern = [8, 8, 8, 8]


class RMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class SwiGLU(nn.Module):

    def __init__(self, d_model: int = 64, hidden_dim : int = 176):
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)
        return self.w_down(gate * up)


class GroupedQueryAttention(nn.Module):

    def __init__(self, n_embd: int = n_embd, n_head: int = n_head, n_kv_head: int = n_kv_head, window_size: int | None = None):
        super().__init__()
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = n_embd // n_head
        self.q_norm = RMSNorm(n_head * self.head_dim)
        self.k_norm = RMSNorm(n_kv_head * self.head_dim)
        self.window_size = window_size
        self.q_proj = nn.Linear(n_embd, n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)

        q = self.q_norm(q).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_norm(k).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        n_rep = self.n_head // self.n_kv_head
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)

        wei = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        causal = torch.tril(torch.ones(T, T, device=x.device))
        if self.window_size is not None:
            causal = torch.triu(causal, diagonal=-(self.window_size - 1))
        mask = causal
        wei = wei.masked_fill(mask == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        out = (wei @ v).transpose(1, 2).contiguous().view(B, T, C)

        return self.o_proj(out)


class ModernBlock(nn.Module):

    def __init__(self, n_embd: int = n_embd, n_head: int = n_head, n_kv_head: int = n_kv_head, window_size: int | None = None):
        super().__init__()
        self.norm1 = RMSNorm(n_embd)
        self.attn = GroupedQueryAttention(n_embd, n_head, n_kv_head, window_size)
        self.norm2 = RMSNorm(n_embd)
        self.ffn = SwiGLU(n_embd)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.norm1(self.attn(x, cos, sin))
        x = x + self.norm2(self.ffn(x))
        return x


class ModernMiniLLM(nn.Module):

    def __init__(self, vocab_size: int = vocab_size, n_embd: int = n_embd, n_head: int = n_head,
                 n_kv_head: int = n_kv_head, n_layer: int = n_layer, block_size: int = block_size,
                 window_pattern: list[int] | None = window_pattern):
        super().__init__()
        head_dim = n_embd // n_head
        cos, sin = precompute_rope_freqs(head_dim, block_size)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        if window_pattern is not None:
            self.blocks = nn.ModuleList(
                [ModernBlock(n_embd, n_head, n_kv_head,
                            window_size=window_pattern[layer_idx] if window_pattern[layer_idx] != -1 else None)
                            for layer_idx in range(n_layer)]
            )
        else:
            self.blocks = nn.ModuleList([ModernBlock(n_embd, n_head, n_kv_head, window_size=None) for _ in range(n_layer)])
        self.norm_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx, targets = None):
        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(x, self.cos, self.sin)
        logits = self.lm_head(self.norm_f(x))

        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss
        return logits, None

    @torch.no_grad()
    def generate(self, prompt_str, max_new_tokens: int = 25):
        was_training = self.training
        self.eval()
        idx = torch.tensor([encode(prompt_str)], device=device)
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])
            next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            idx = torch.cat([idx, next_id], dim=1)
        self.train(was_training)
        return decode(idx[0].tolist())


model = ModernMiniLLM().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

word = "9x7w5t3r1p0m"

for step in range(1001):
    xb, yb = get_batch()
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % 200 == 0:
        test_out = model.generate(f"{word}>")
        print(f"Step {step:3d} | Loss: {loss.item():.4f} | Test '{word}>' -> '{test_out}'")

checkpoint = {
    "model_state_dict": model.state_dict(),
    "config": {
        "vocab_size": vocab_size,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_kv_head": n_kv_head,
        "n_layer": n_layer,
        "block_size": block_size,
        "window_pattern": window_pattern
    },
}
path = "modern_mini_llm.pt"
torch.save(checkpoint, path)

ckpt = torch.load(path, map_location=device)
loaded = ModernMiniLLM(**ckpt["config"]).to(device)
loaded.load_state_dict(ckpt["model_state_dict"])
loaded.eval()
assert model.generate(f"{word}>") == loaded.generate(f"{word}>")