"""
SmolLM2-135M: A modern Llama-3 style transformer
Implements RoPE, RMSNorm, GQA, and SwiGLU
"""
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class SmolLM2Config:
    """Configuration for SmolLM2-135M model"""
    dim: int = 576                    # Hidden dimension
    n_layers: int = 30                # Number of transformer layers
    n_heads: int = 9                  # Number of query heads
    n_kv_heads: int = 3               # Number of key/value heads (GQA)
    vocab_size: int = 49152           # Vocabulary size
    intermediate_size: int = 1536     # MLP hidden dimension
    max_seq_len: int = 8192           # Maximum sequence length (from HF config)
    rope_theta: float = 100000.0      # RoPE base frequency (from HF config)
    norm_eps: float = 1e-5            # RMSNorm epsilon
    

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization
    More stable and efficient than LayerNorm for deep models
    """
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    
    def forward(self, x):
        # x: (B, T, dim)
        # Calculate RMS: sqrt(mean(x^2))
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        # Normalize and scale
        return (x / rms) * self.weight


class RoPE(nn.Module):
    """
    Rotary Position Embeddings
    Applies rotation to Q and K based on position
    """
    def __init__(self, head_dim, max_seq_len=8192, theta=100000.0):
        super().__init__()
        self.head_dim = head_dim
        
        # Precompute frequencies - standard Llama approach
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)
        
        # Precompute cos and sin for all positions
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # (max_seq_len, head_dim/2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (max_seq_len, head_dim)
        self.register_buffer("cos_cached", emb.cos())
        self.register_buffer("sin_cached", emb.sin())
    
    def forward(self, x, start_pos=0):
        """
        Apply rotary embeddings to x using the standard Llama approach
        x: (B, n_heads, T, head_dim)
        """
        B, n_heads, T, head_dim = x.shape
        
        # Get cos and sin for this sequence
        cos = self.cos_cached[start_pos:start_pos + T]  # (T, head_dim)
        sin = self.sin_cached[start_pos:start_pos + T]  # (T, head_dim)
        
        # Reshape for broadcasting: (1, 1, T, head_dim)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        
        # Rotate using the real-valued formula
        # x_rot = [x1*cos - x2*sin, x1*sin + x2*cos]
        x1 = x[..., : head_dim // 2]
        x2 = x[..., head_dim // 2 :]
        
        rotated = torch.cat([
            x1 * cos[..., : head_dim // 2] - x2 * sin[..., head_dim // 2 :],
            x1 * sin[..., : head_dim // 2] + x2 * cos[..., head_dim // 2 :]
        ], dim=-1)
        
        return rotated


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA)
    Uses fewer KV heads than Q heads for efficiency
    """
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads          # 9 query heads
        self.n_kv_heads = config.n_kv_heads    # 3 kv heads
        self.head_dim = config.dim // config.n_heads  # 64
        self.n_rep = self.n_heads // self.n_kv_heads  # 3 (repetition factor)
        
        # Projections
        self.q_proj = nn.Linear(config.dim, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.dim, config.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.dim, bias=False)
        
        # RoPE for positional encoding
        self.rope = RoPE(self.head_dim, config.max_seq_len, config.rope_theta)
        
        # Mark output projection for scaled initialization
        self.o_proj.NANOGPT_SCALE_INIT = 1
    
    def forward(self, x):
        B, T, C = x.size()
        
        # Project to Q, K, V
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # (B, n_heads, T, head_dim)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, n_kv_heads, T, head_dim)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE to Q and K
        q = self.rope(q)
        k = self.rope(k)
        
        # Expand KV heads to match Q heads (for GQA)
        # Repeat each KV head n_rep times
        if self.n_kv_heads != self.n_heads:
            k = k.repeat_interleave(self.n_rep, dim=1)  # (B, n_heads, T, head_dim)
            v = v.repeat_interleave(self.n_rep, dim=1)
        
        # Use Flash Attention (SDPA)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        
        # Reshape and project output
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.o_proj(y)
        return y


class SwiGLU(nn.Module):
    """
    SwiGLU Feed-Forward Network
    Uses gated activation with 3 linear layers
    """
    def __init__(self, config):
        super().__init__()
        self.w1 = nn.Linear(config.dim, config.intermediate_size, bias=False)  # Gate
        self.w2 = nn.Linear(config.intermediate_size, config.dim, bias=False)  # Down
        self.w3 = nn.Linear(config.dim, config.intermediate_size, bias=False)  # Up
        
        # Mark down projection for scaled initialization
        self.w2.NANOGPT_SCALE_INIT = 1
    
    def forward(self, x):
        # SwiGLU: swish(W1(x)) * W3(x), then project down with W2
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    """
    Single transformer block with Pre-RMSNorm architecture
    """
    def __init__(self, config):
        super().__init__()
        self.attention_norm = RMSNorm(config.dim, config.norm_eps)
        self.attention = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.dim, config.norm_eps)
        self.feed_forward = SwiGLU(config)
    
    def forward(self, x):
        # Attention with residual
        x = x + self.attention(self.attention_norm(x))
        # Feed-forward with residual
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class SmolLM2(nn.Module):
    """
    SmolLM2-135M: Modern Llama-style transformer
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Token embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.dim)
        
        # Transformer blocks
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        
        # Final normalization
        self.norm = RMSNorm(config.dim, config.norm_eps)
        
        # Output head (tied with embeddings)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.embed_tokens.weight = self.lm_head.weight  # Weight tying
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights following Llama/GPT-2 style"""
        if isinstance(module, nn.Linear):
            std = 0.02
            # Scale down residual projections for stability
            if hasattr(module, 'NANOGPT_SCALE_INIT'):
                std *= (2 * self.config.n_layers) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx, targets=None):
        """
        Forward pass
        idx: (B, T) token indices
        targets: (B, T) target indices for loss calculation
        """
        B, T = idx.size()
        
        # Token embeddings (no position embeddings - RoPE handles this)
        x = self.embed_tokens(idx)  # (B, T, dim)
        
        # Pass through all transformer blocks
        for layer in self.layers:
            x = layer(x)
        
        # Final normalization
        x = self.norm(x)
        
        # Output logits
        logits = self.lm_head(x)  # (B, T, vocab_size)
        
        # Calculate loss if targets provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        
        return logits, loss
    
    @classmethod
    def from_pretrained(cls, model_name="HuggingFaceTB/SmolLM2-135M"):
        """
        Load pretrained SmolLM2 weights from HuggingFace
        """
        print(f"Loading pretrained weights from {model_name}...")
        
        from transformers import AutoModelForCausalLM
        
        # Load HF model
        hf_model = AutoModelForCausalLM.from_pretrained(model_name)
        hf_state = hf_model.state_dict()
        
        # Create our model
        config = SmolLM2Config()
        model = cls(config)
        our_state = model.state_dict()
        
        # Build key mapping dictionary
        key_mapping = {}
        
        for hf_key in hf_state.keys():
            # Skip RoPE buffers (we compute these ourselves)
            if 'inv_freq' in hf_key or 'rotary_emb' in hf_key:
                continue
            
            # Build our corresponding key
            our_key = hf_key
            
            # Remove 'model.' prefix
            if our_key.startswith('model.'):
                our_key = our_key[6:]  # Remove 'model.'
            
            # Map attention naming
            our_key = our_key.replace('.self_attn.', '.attention.')
            
            # Map MLP naming
            our_key = our_key.replace('.mlp.gate_proj.', '.feed_forward.w1.')
            our_key = our_key.replace('.mlp.down_proj.', '.feed_forward.w2.')
            our_key = our_key.replace('.mlp.up_proj.', '.feed_forward.w3.')
            
            # Map norm naming
            our_key = our_key.replace('.input_layernorm.', '.attention_norm.')
            our_key = our_key.replace('.post_attention_layernorm.', '.ffn_norm.')
            
            # Check if key exists in our model
            if our_key in our_state:
                key_mapping[hf_key] = our_key
            else:
                print(f"Warning: Could not map HF key: {hf_key} -> {our_key}")
        
        # Copy weights
        loaded_count = 0
        with torch.no_grad():
            for hf_key, our_key in key_mapping.items():
                if hf_state[hf_key].shape == our_state[our_key].shape:
                    our_state[our_key].copy_(hf_state[hf_key])
                    loaded_count += 1
                else:
                    print(f"Shape mismatch: {hf_key} {hf_state[hf_key].shape} vs {our_key} {our_state[our_key].shape}")
        
        # Count non-RoPE parameters in our model
        our_non_rope_params = sum(1 for k in our_state.keys() if 'rope.freqs_cis' not in k)
        
        print(f"Loaded {loaded_count}/{our_non_rope_params} parameters (excluding RoPE buffers)")
        
        if loaded_count == our_non_rope_params:
            print("✅ All parameters loaded successfully!")
        else:
            print(f"⚠️  {our_non_rope_params - loaded_count} parameters not loaded")
        
        return model


def count_parameters(model):
    """Calculate total parameters in the model"""
    total = sum(p.numel() for p in model.parameters())
    
    # Breakdown by component
    breakdown = {}
    breakdown['Token Embeddings'] = model.embed_tokens.weight.numel()
    
    # Single layer
    if len(model.layers) > 0:
        layer = model.layers[0]
        layer_params = sum(p.numel() for p in layer.parameters())
        breakdown['Per Layer'] = layer_params
        breakdown['All Layers'] = layer_params * len(model.layers)
    
    breakdown['Final Norm'] = model.norm.weight.numel()
    breakdown['LM Head'] = 0  # Tied with embeddings
    breakdown['Total'] = total
    
    return breakdown


if __name__ == "__main__":
    # Test the model
    config = SmolLM2Config()
    model = SmolLM2(config)
    
    print("SmolLM2-135M Architecture")
    print("=" * 50)
    print(f"Layers: {config.n_layers}")
    print(f"Hidden Dim: {config.dim}")
    print(f"Q Heads: {config.n_heads}, KV Heads: {config.n_kv_heads}")
    print(f"Vocab: {config.vocab_size}")
    print()
    
    # Count parameters
    breakdown = count_parameters(model)
    print("Parameter Breakdown:")
    for name, count in breakdown.items():
        print(f"  {name}: {count:,}")
    print()
    
    # Test forward pass
    x = torch.randint(0, config.vocab_size, (2, 128))  # (B=2, T=128)
    y = torch.randint(0, config.vocab_size, (2, 128))
    
    logits, loss = model(x, y)
    print(f"Forward pass test:")
    print(f"  Input: {x.shape}")
    print(f"  Logits: {logits.shape}")
    print(f"  Loss: {loss.item():.4f} (should be ~ln({config.vocab_size}) = {math.log(config.vocab_size):.4f})")

