"""
Gradio App for SmolLM2-135M Shakespeare Generator
"""
import gradio as gr
import torch
import torch.nn as nn
from torch.nn import functional as F
import tiktoken
import math
from dataclasses import dataclass


@dataclass
class SmolLM2Config:
    """Configuration for SmolLM2-135M model"""
    dim: int = 576
    n_layers: int = 30
    n_heads: int = 9
    n_kv_heads: int = 3
    vocab_size: int = 49152
    intermediate_size: int = 1536
    max_seq_len: int = 8192
    rope_theta: float = 100000.0
    norm_eps: float = 1e-5


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class RoPE(nn.Module):
    def __init__(self, head_dim, max_seq_len=8192, theta=100000.0):
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())
    
    def forward(self, x, start_pos=0):
        B, n_heads, T, head_dim = x.shape
        cos = self.cos_cached[start_pos:start_pos + T].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[start_pos:start_pos + T].unsqueeze(0).unsqueeze(0)
        x1 = x[..., : head_dim // 2]
        x2 = x[..., head_dim // 2 :]
        rotated = torch.cat([
            x1 * cos[..., : head_dim // 2] - x2 * sin[..., head_dim // 2 :],
            x1 * sin[..., : head_dim // 2] + x2 * cos[..., head_dim // 2 :]
        ], dim=-1)
        return rotated


class GroupedQueryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.dim // config.n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        
        self.q_proj = nn.Linear(config.dim, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.dim, bias=False)
        
        self.rope = RoPE(self.head_dim, config.max_seq_len, config.rope_theta)
        self.o_proj.NANOGPT_SCALE_INIT = 1
    
    def forward(self, x):
        B, T, C = x.size()
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        
        q = self.rope(q)
        k = self.rope(k)
        
        if self.n_kv_heads != self.n_heads:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.o_proj(y)
        return y


class SwiGLU(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.w1 = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.dim, bias=False)
        self.w3 = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.w2.NANOGPT_SCALE_INIT = 1
    
    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(config.dim, config.norm_eps)
        self.attention = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.dim, config.norm_eps)
        self.feed_forward = SwiGLU(config)
    
    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class SmolLM2(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.dim, config.norm_eps)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.embed_tokens.weight = self.lm_head.weight
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std *= (2 * self.config.n_layers) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx):
        B, T = idx.size()
        x = self.embed_tokens(idx)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits


# Load model
print("Loading SmolLM2-135M model...")
config = SmolLM2Config()
model = SmolLM2(config)

try:
    model.load_state_dict(torch.load("smollm2_final.pt", map_location=torch.device('cpu')))
    print("Model loaded successfully!")
except FileNotFoundError:
    print("Warning: smollm2_final.pt not found. Using random weights for demo.")

model.eval()


def generate_text(prompt, max_length=150, temperature=0.8):
    """Generate text from the model"""
    if not prompt:
        return "Please enter a prompt (e.g., 'ROMEO:')"
    
    enc = tiktoken.get_encoding('gpt2')
    
    try:
        tokens = enc.encode(prompt)
        # Clip to vocab size
        tokens = [min(t, 49151) for t in tokens]
        x = torch.tensor(tokens).unsqueeze(0)
        
        with torch.no_grad():
            while x.size(1) < max_length:
                logits = model(x)
                logits = logits[:, -1, :] / temperature
                probs = F.softmax(logits, dim=-1)
                
                # Top-k sampling
                topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
                ix = torch.multinomial(topk_probs, 1)
                xcol = torch.gather(topk_indices, -1, ix)
                x = torch.cat((x, xcol), dim=1)
        
        # Decode with vocab handling
        result_tokens = [min(t, 50256) for t in x[0].tolist()]
        return enc.decode(result_tokens)
    
    except Exception as e:
        return f"Error during generation: {str(e)}"


# Gradio Interface
demo = gr.Interface(
    fn=generate_text,
    inputs=[
        gr.Textbox(label="Prompt", placeholder="e.g., ROMEO:"),
        gr.Slider(minimum=50, maximum=300, value=150, step=10, label="Max Length"),
        gr.Slider(minimum=0.1, maximum=2.0, value=0.8, step=0.1, label="Temperature")
    ],
    outputs=gr.Textbox(label="Generated Shakespeare", lines=15),
    title="SmolLM2-135M Shakespeare Generator",
    description="A 135M parameter Llama-style transformer trained on Shakespeare. Uses RoPE, RMSNorm, GQA, and SwiGLU.",
    examples=[
        ["ROMEO:", 150, 0.8],
        ["JULIET:", 200, 0.9],
        ["First Citizen:", 100, 0.7]
    ]
)

if __name__ == "__main__":
    demo.launch()

