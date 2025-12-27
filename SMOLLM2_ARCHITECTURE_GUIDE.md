# SmolLM2-135M Architecture Guide

## Introduction
SmolLM2-135M is a modern Llama-3 style decoder-only transformer with 135 million parameters. Unlike GPT-2, it uses four key architectural innovations that make it more efficient and stable for deep networks.

---

## Key Architectural Differences from GPT-2

| Component | GPT-2 (124M) | SmolLM2 (135M) |
|-----------|-------------|----------------|
| **Depth** | 12 layers | **30 layers** |
| **Width** | 768 | **576** |
| **Normalization** | LayerNorm | **RMSNorm** |
| **Position Encoding** | Absolute (wpe) | **RoPE** |
| **MLP Activation** | GELU (2 layers) | **SwiGLU (3 layers)** |
| **Attention** | Multi-Head (12 heads) | **GQA (9Q/3KV)** |

---

## Component 1: RMSNorm (Root Mean Square Normalization)

### What it does
RMSNorm is a simplified version of LayerNorm that only normalizes the scale, not the center.

### Mathematical Formula
For an input vector `x`:

$$\text{RMSNorm}(x) = \frac{x}{\text{RMS}(x)} \cdot \gamma$$

Where:

$$\text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}$$

### Key Differences from LayerNorm
- **No Mean Subtraction**: LayerNorm does `(x - mean) / std`. RMSNorm skips the mean part.
- **No Bias**: Only has a learnable weight vector (gamma), no bias.
- **Faster**: Fewer operations (7 FLOPs vs 10 FLOPs per element).
- **More Stable**: For very deep networks (30+ layers), removing the mean calculation prevents certain numerical instabilities.

### Implementation
```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        # x: (B, T, dim)
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight
```

---

## Component 2: RoPE (Rotary Position Embeddings)

### What it does
Instead of adding a fixed position vector to every token (like GPT-2's `wpe`), RoPE **rotates** the Query and Key vectors by an angle that depends on their position in the sequence.

### Why it's better
1. **Relative Positions**: The model automatically learns "distance" between tokens (token at position 5 vs position 10).
2. **Extrapolation**: Unlike absolute embeddings, RoPE can handle sequences longer than what it was trained on.
3. **No Extra Parameters**: GPT-2's `wpe` had 1024 × 768 = 0.79M parameters. RoPE has **zero** parameters.

### Mathematical Formula
For each head dimension pair `(i, i+1)`, we rotate by angle `θ * position`:

$$\begin{bmatrix} q_i' \\ q_{i+1}' \end{bmatrix} = \begin{bmatrix} \cos(\theta \cdot m) & -\sin(\theta \cdot m) \\ \sin(\theta \cdot m) & \cos(\theta \cdot m) \end{bmatrix} \begin{bmatrix} q_i \\ q_{i+1} \end{bmatrix}$$

Where `θ` (theta) is a base frequency (typically 10000), and `m` is the token position.

### Implementation Strategy
```python
def precompute_rope_freqs(dim, max_seq_len, theta=10000.0):
    # Compute frequencies for each dimension pair
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len)
    freqs = torch.outer(t, freqs)  # (seq_len, dim/2)
    return torch.polar(torch.ones_like(freqs), freqs)  # e^(i*theta)

def apply_rotary_emb(x, freqs):
    # x: (B, n_heads, T, head_dim)
    # Convert to complex, apply rotation, convert back
    x_complex = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
    x_rotated = x_complex * freqs
    return torch.view_as_real(x_rotated).flatten(-2)
```

---

## Component 3: Grouped Query Attention (GQA)

### What it does
Instead of having 9 separate Key and Value projections (one per Query head), GQA only uses **3** Key/Value projections. Each KV head is "shared" by **3 Query heads**.

### Why it's better
1. **Memory Efficiency**: The KV cache (used during generation) is 3x smaller.
2. **Speed**: Fewer matrix multiplications during attention.
3. **Quality**: Research shows GQA performs nearly as well as full Multi-Head Attention.

### Architecture
```
Query Heads:  [Q1] [Q2] [Q3] | [Q4] [Q5] [Q6] | [Q7] [Q8] [Q9]
                 ↓    ↓    ↓       ↓    ↓    ↓       ↓    ↓    ↓
KV Heads:         [K1, V1]      [K2, V2]      [K3, V3]
```

### Parameter Count Difference
- **Multi-Head Attention (MHA)**: `dim * 3 * dim` (Q, K, V all same size)
- **Grouped Query Attention (GQA)**: `dim * dim` (Q) + `dim * (dim/3) * 2` (K, V)

---

## Component 4: SwiGLU (Swish-Gated Linear Unit)

### What it does
SwiGLU is a "gated" activation function that uses **3 linear layers** instead of 2. It applies a "Swish" activation to one pathway and multiplies it with another pathway.

### Mathematical Formula

$$\text{SwiGLU}(x) = \text{Swish}(W_1(x)) \odot W_3(x)$$

$$\text{Output} = W_2(\text{SwiGLU}(x))$$

Where:
- $\text{Swish}(x) = x \cdot \sigma(x)$ (also called SiLU)
- $\odot$ is element-wise multiplication

### Why it's better
1. **Non-Linearity**: The gating mechanism allows the model to "choose" which parts of the signal to amplify or dampen.
2. **Performance**: Research (Shazeer 2020) showed GLU variants consistently outperform GELU in language models.
3. **Modern Standard**: Used in Llama, PaLM, and most post-2022 models.

### Implementation
```python
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)  # Gate
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)  # Down projection
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)  # Up projection
    
    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
```

---

## SmolLM2-135M Full Specification

### Architecture
- **Parameters**: 135,175,680 (~135M)
- **Layers**: 30
- **Hidden Dim**: 576
- **Intermediate (MLP)**: 1536
- **Heads (Q)**: 9
- **Heads (KV)**: 3
- **Head Dim**: 64 (576 / 9)
- **Vocab Size**: 49,152
- **Context Length**: 2048
- **Rope Theta**: 10000.0

### Parameter Breakdown
1. **Token Embeddings**: 49,152 × 576 = 28,311,552
2. **Per-Layer Components (×30)**:
   - Q Projection: 576 × 576 = 331,776
   - K Projection: 576 × 192 = 110,592 (3 heads × 64)
   - V Projection: 576 × 192 = 110,592
   - Output Projection: 576 × 576 = 331,776
   - SwiGLU (3 projections): 576×1536 + 1536×576 + 576×1536 = 2,654,208
   - RMSNorm (2 per layer): 576 × 2 = 1,152
3. **Final RMSNorm**: 576
4. **LM Head**: Shared with embeddings (0 new params)

**Total**: ~135M parameters

---

## Training Speedups

### Universal Optimizations
1. **Flash Attention**: `F.scaled_dot_product_attention(q, k, v, is_causal=True)`
2. **Mixed Precision**: `torch.autocast(device_type, dtype=torch.bfloat16)`
3. **Weight Tying**: Share `embed_tokens.weight` with `lm_head.weight`
4. **Gradient Clipping**: `torch.nn.utils.clip_grad_norm_(params, 1.0)`
5. **Fused AdamW**: `torch.optim.AdamW(..., fused=True)` if available
6. **LR Schedule**: Linear warmup (100 steps) + Cosine decay

### Hardware-Specific
**Apple M3 Max**:
- Use `device = "mps"`
- Call `torch.mps.synchronize()` before timing measurements
- Prefer `float16` over `bfloat16` for slightly better M3 performance

**NVIDIA (Colab)**:
- `torch.compile(model)` for 30-50% speedup
- `torch.set_float32_matmul_precision('high')` for TF32
- `torch.backends.cudnn.benchmark = True` for auto-tuning

---

## Checkpoint Structure (Critical for Assignment)

To pass the "resume test", you MUST save:
```python
checkpoint = {
    'step': current_step,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'scheduler_state_dict': scheduler.state_dict(),
    'rng_state': torch.get_rng_state(),
    'loss': current_loss
}
```

When resuming, load ALL of these to ensure step 5001 continues exactly where 5000 left off.

---

## Expected Training Timeline (M3 Max)

With batch size B=8, T=256:
- **Step 0**: Loss ~10.8 (random guessing on 49K vocab)
- **Step 500**: Loss ~6-7 (basic grammar)
- **Step 1000**: Loss ~4-5 (sentence structure)
- **Step 2500**: Loss ~2-3 (coherent Shakespeare style)
- **Step 5000**: Loss ~1.5-2.0 (memorizing specific patterns)

Total training time: Approximately 2-3 hours on M3 Max, 30-60 minutes on Colab with T4.

