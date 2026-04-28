import torch
import torch.nn as nn
import torch.nn.functional as F
import time

# ---- reuse from your existing code ----
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    # cos/sin come in as [seq_len, head_dim] already (cat done in RotaryPositionEmbedding)
    # just unsqueeze for broadcasting to [1, 1, seq_len, head_dim]
    cos_q = cos[:q.shape[2]].unsqueeze(0).unsqueeze(0)
    sin_q = sin[:q.shape[2]].unsqueeze(0).unsqueeze(0)
    cos_k = cos[:k.shape[2]].unsqueeze(0).unsqueeze(0)
    sin_k = sin[:k.shape[2]].unsqueeze(0).unsqueeze(0)

    # no torch.cat here — cos/sin are already head_dim wide
    return (q * cos_q) + (rotate_half(q) * sin_q), \
           (k * cos_k) + (rotate_half(k) * sin_k)

class RotaryPositionEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len=2048, base=10000):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self._precompute_freqs_cis()

    def _precompute_freqs_cis(self):
        seq_lens = torch.arange(self.max_seq_len, device=self.inv_freq.device)
        freqs    = torch.einsum("i,j->ij", seq_lens, self.inv_freq)
        emb      = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", torch.cos(emb))
        self.register_buffer("sin", torch.sin(emb))

    def forward(self, seq_len, device=None):
        return self.cos[:seq_len], self.sin[:seq_len]

# -------------------------------------------------------

class AttentionOnly(nn.Module):
    def __init__(self, model_dim, num_heads, attention_dropout=0.0,
                 use_rotary_pos_emb=False, max_seq_len=2048):
        super().__init__()
        assert model_dim % num_heads == 0, "model_dim must be divisible by num_heads"

        self.num_heads  = num_heads
        self.head_dim   = model_dim // num_heads
        self.model_dim  = model_dim

        self.q_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.k_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.v_proj = nn.Linear(model_dim, model_dim, bias=False)
        self.o_proj = nn.Linear(model_dim, model_dim, bias=False)

        self.attention_dropout    = attention_dropout
        self.use_rotary_pos_emb   = use_rotary_pos_emb
        if use_rotary_pos_emb:
            self.rotary_emb = RotaryPositionEmbedding(
                dim=self.head_dim,              # fix: was head_dim//2 in original
                max_seq_len=max_seq_len
            )

    def forward(self, x):
        # x: (B, S, D)
        B, S, _ = x.shape

        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        # q, k, v: (B, H, S, head_dim)

        if self.use_rotary_pos_emb:
            cos, sin = self.rotary_emb(S, device=x.device)
            q, k     = apply_rotary_pos_emb(q, k, cos, sin)

        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=True
            )

        out = out.transpose(1, 2).contiguous().view(B, S, self.model_dim)
        return self.o_proj(out)


def benchmark_attention(
    batch_size  = 4,
    seq_len     = 2048,
    model_dim   = 5120,
    num_heads   = 8,
    dtype       = torch.bfloat16,
    WARMUP_ITER = 0,
    BENCH_ITER  = 100,
):
    device = torch.device("cuda")
    model  = AttentionOnly(model_dim, num_heads, use_rotary_pos_emb=True).to(device, dtype)
    model.train()

    x = torch.randn(batch_size, seq_len, model_dim, dtype=dtype, device=device, requires_grad=True)

    def fwd_bwd():
        out  = model(x)
        loss = out.sum()
        loss.backward()
        # zero grads so memory doesn't grow across iterations
        model.zero_grad(set_to_none=True)
        x.grad = None

    # --- warmup ---
    for _ in range(WARMUP_ITER):
        fwd_bwd()
    torch.cuda.synchronize()

    # --- benchmark ---
    start = time.perf_counter()
    for _ in range(BENCH_ITER):
        fwd_bwd()
    torch.cuda.synchronize()
    end = time.perf_counter()

    avg_ms = (end - start) * 1000 / BENCH_ITER

    # FLOPs: fwd = 4*B*H*S^2*D_head + 8*B*S*D^2 (proj)
    #        bwd ~ 2x fwd  =>  mm_coef = 3
    head_dim       = model_dim // num_heads
    flops_attn_fwd = 4 * batch_size * num_heads * seq_len**2 * head_dim   # QK^T + score*V
    flops_proj_fwd = 8 * batch_size * seq_len * model_dim**2              # Q,K,V,O projections
    flops_fwd      = flops_attn_fwd + flops_proj_fwd
    flops_total    = 3 * flops_fwd                                        # fwd + bwd
    tflops         = (flops_total / avg_ms) * 1e-9
    '''
    print(f"avg latency : {avg_ms:.3f} ms")
    print(f"throughput  : {tflops:.2f} TFLOPS")
    print(f"  (attn fwd flops : {flops_attn_fwd * 1e-12:.4f} TF)")
    print(f"  (proj fwd flops : {flops_proj_fwd * 1e-12:.4f} TF)")
    '''
    return avg_ms, tflops

if __name__ == "__main__":
    model_dim = 5120
    print(f"{'batch_size':<12} {'num_heads':<12} {'head_dim':<12} {'latency (ms)':<16} {'TFLOPS':<10}")
    print("-" * 72)
    for bs in [1, 2, 4, 8, 16]:
        for num_heads in [20, 40]:
            head_dim = model_dim // num_heads
            try:
                avg_ms, tflops = benchmark_attention(batch_size=bs, model_dim=model_dim, num_heads=num_heads)
                print(f"{bs:<12} {num_heads:<12} {head_dim:<12} {avg_ms:<16.3f} {tflops:<10.2f}")

            except Exception as e:
                print(f"Failes for {bs}x{num_heads}x{head_dim} due to{e}")
