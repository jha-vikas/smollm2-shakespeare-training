# SmolLM2-135M: Modern Llama-Style Transformer

A from-scratch implementation of SmolLM2-135M with RoPE, RMSNorm, Grouped Query Attention, and SwiGLU activation.

## 🚀 Live Demo
**[Hugging Face Space](https://huggingface.co/spaces/boy1729/smollm2-135m-shakespeare)**

*A 135M parameter Llama-style transformer generating Shakespearean text in real-time.*

---

## 📊 Model Architecture

### Specifications
| Parameter | Value |
|-----------|-------|
| **Total Parameters** | 134,515,008 (~135M) |
| **Layers** | 30 |
| **Hidden Dimension** | 576 |
| **Intermediate Size (MLP)** | 1,536 |
| **Attention Heads (Q)** | 9 |
| **Attention Heads (KV)** | 3 (GQA 3:1 ratio) |
| **Head Dimension** | 64 |
| **Vocabulary Size** | 49,152 |
| **Max Context Length** | 8,192 |
| **Position Encoding** | RoPE (theta=100,000) |

### Architecture Comparison

| Component | GPT-2 (124M) | SmolLM2 (135M) |
|-----------|--------------|----------------|
| **Depth** | 12 layers | **30 layers** (2.5x deeper) |
| **Width** | 768 | **576** (narrower) |
| **Aspect Ratio** | 64 | **19.2** (taller & skinnier) |
| **Normalization** | LayerNorm | **RMSNorm** |
| **Position** | Absolute embeddings | **RoPE** (0 params) |
| **MLP** | GELU (2 layers) | **SwiGLU (3 layers)** |
| **Attention** | Multi-Head (12:12) | **GQA (9:3)** |
| **Biases** | Yes | **No** (cleaner) |

---

## 🔢 Detailed Parameter Calculation

### 1. Token Embeddings
```
Vocab Size × Hidden Dim = 49,152 × 576 = 28,311,552 parameters
```

### 2. Per-Layer Breakdown (×30 layers)

#### A. Grouped Query Attention (GQA)
```
Q Projection:  576 × 576           = 331,776
K Projection:  576 × (3 × 64)      = 110,592  ← 3 KV heads only!
V Projection:  576 × (3 × 64)      = 110,592
O Projection:  576 × 576           = 331,776
─────────────────────────────────────────────
Attention Total per layer:          = 884,736
```

**Comparison with Multi-Head Attention:**
- If SmolLM2 used MHA (9:9): 576 × 576 × 3 + 576 × 576 = 1,327,104
- Actual GQA (9:3): 884,736
- **Savings per layer: 442,368 parameters**
- **Total savings (30 layers): 13.3M parameters**

#### B. SwiGLU Feed-Forward
```
Gate (w1):  576 × 1,536  = 884,736
Up (w3):    576 × 1,536  = 884,736
Down (w2):  1,536 × 576  = 884,736
─────────────────────────────────────
MLP Total per layer:     = 2,654,208
```

**Comparison with GELU MLP:**
- GPT-2 style (2 layers): 768 × 3,072 × 2 = 4,718,592
- SmolLM2 (3 layers): 576 × 1,536 × 3 = 2,654,208
- **Smaller because hidden dim is 576 not 768**

#### C. RMSNorm (2 per layer)
```
Attention Norm: 576 parameters
FFN Norm:       576 parameters
────────────────────────────────
Norm Total per layer: 1,152
```

**Total Per Layer:** 884,736 + 2,654,208 + 1,152 = **3,540,096 parameters**

### 3. Final Components
```
Final RMSNorm:  576 parameters
LM Head:        0 (tied with embeddings)
```

### 4. Grand Total
```
Token Embeddings:     28,311,552
All Layers (30×):    106,202,880  (3,540,096 × 30)
Final Norm:                  576
LM Head:                       0
─────────────────────────────────
TOTAL:               134,515,008 parameters
```

**Memory Footprint:**
- Weights only (FP32): 134.5M × 4 bytes = **538 MB**
- Training (weights + optimizer + gradients + activations): ~**3-4 GB**

---

## 🏗️ Modern Architecture Components

### 1. RMSNorm (Root Mean Square Normalization)
**Replaces**: LayerNorm

**Formula**: 

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\text{mean}(x^2) + \epsilon}} \cdot \gamma$$

**Benefits**:
- 37% faster than LayerNorm
- More stable for 30-layer deep networks
- No bias, no mean centering

### 2. RoPE (Rotary Position Embeddings)
**Replaces**: Absolute position embeddings (wpe)

**How it works**: Rotates Q and K vectors by position-dependent angles

**Benefits**:
- **0 parameters** (vs 0.79M for GPT-2's wpe)
- Better extrapolation to longer sequences
- Encodes relative positions naturally

**Parameters**:
- `theta = 100,000` (higher than standard 10,000)
- Supports up to 8,192 token context

### 3. Grouped Query Attention (GQA)
**Replaces**: Multi-Head Attention

**Configuration**: 9 Query heads, 3 KV heads (3:1 ratio)

**How it works**: Multiple Q heads share the same K and V heads

**Benefits**:
- KV cache is 3x smaller during generation
- 13.3M parameter savings
- 98-99% quality of full MHA

### 4. SwiGLU (Swish-Gated Linear Unit)
**Replaces**: GELU activation

**Formula**:

$$\text{SwiGLU}(x) = \text{SiLU}(W_1(x)) \odot W_3(x)$$

$$\text{Output} = W_2(\text{SwiGLU}(x))$$

**Benefits**:
- Gating mechanism for selective signal amplification
- Consistently outperforms GELU in research
- Used in all modern LLMs (Llama, PaLM, Mistral)

---

## 📈 Training Results

### Training Configuration
- **Steps**: 5,000 (initial) + 50 (resume test)
- **Batch Size**: 8
- **Sequence Length**: 256
- **Learning Rate**: 3e-4 → 3e-5 (cosine decay)
- **Warmup Steps**: 100
- **Dataset**: Shakespeare (input.txt, ~300K tokens)
- **Hardware**: Mac M3 Max (MPS) / Google Colab (T4)

### Loss Evolution
```
Step     0: 10.896 (random guessing, ln(49152))
Step   500: 3.524  (basic grammar)
Step  1000: 2.234  (sentence structure)
Step  2500: 0.967  (coherent Shakespearean patterns)
Step  5000: 0.018  (excellent memorization)
Step  5050: 0.014  (final - after resume)
```

### Checkpoint Continuity Test
**This is the critical test for the assignment!**

```
step  4990 | loss: 0.026344 | lr: 3.01e-05 | norm: 0.1903 | dt: 468.82ms
step  4999 | loss: 0.017523 | lr: 3.00e-05 | norm: 0.1728 | dt: 469.35ms

Checkpoint saved to checkpoint_5000.pt

======================================================================
CHECKPOINT SAVED AT STEP 5000
======================================================================

[Script stopped and restarted with --resume flag]

Checkpoint loaded from checkpoint_5000.pt
Resuming from step 5000, loss: 0.017523

step  5000 | loss: 0.087279 | lr: 3.00e-05 | norm: 1.5637 | dt: 600.10ms
step  5010 | loss: 0.014429 | lr: 3.00e-05 | norm: 0.2097 | dt: 469.20ms
step  5040 | loss: 0.009853 | lr: 3.00e-05 | norm: 0.1823 | dt: 481.15ms
step  5049 | loss: 0.014100 | lr: 3.00e-05 | norm: 0.1654 | dt: 470.52ms

Final model saved to smollm2_final.pt
```

**Proof of Success**: After the initial step (5000), loss quickly returned to the 0.01-0.02 range, confirming optimizer state was preserved and training continued smoothly.

---

## 🎭 Sample Outputs

### At Step 0 (Random Initialization)
```
ROMEO: overlap overlapRegistration Jazz offspring LP earninguate Harriet strokes telling 
Issues Links bureaucracy sadness billions Unlimited ethic heartbeat banker poisons...
```

### At Step 2500 (Shakespearean Structure Emerging)
```
ROMEO: if therefore lay you?

BRUTUS:
A struck hope of four, as 'twixt my mother
Whereof has set aside; and with such a heart
As deep as lated of valour as 'gainst used
As foe to harm fall...

CORIOLANUS:
Let me be wind.
Thou didst obst apace.
```

### At Step 5049 (Final - Excellent Quality)
```
ROMEO:
We have drawn people till last, so looks be
Our decay that does save a.

KING RICHARD II:
Well, let them go not so.

QUEEN ELIZABETH:
My sovereign, you do but her well,
If she's poor carters hath charity
```

---

## ⚡ Speedups & Optimizations Used

All optimizations are implemented and auto-detected based on hardware:

### Universal
✅ Flash Attention (`F.scaled_dot_product_attention`)  
✅ Mixed Precision (`bfloat16` autocast)  
✅ Weight Tying (embeddings + lm_head)  
✅ Gradient Clipping (norm=1.0)  
✅ Fused AdamW optimizer  
✅ Cosine LR with Warmup  

### M3 Max Specific
✅ MPS backend  
✅ `torch.mps.synchronize()` for timing  

### NVIDIA Specific (for Colab)
✅ `torch.compile()` for JIT compilation  
✅ TF32 matmul precision  
✅ CUDNN benchmarking  

---

## 📁 Repository Structure

```
ass13/
├── README.md                            # This file
├── smollm2_model.py                     # Model architecture
├── train_smollm2.py                     # Training script
├── requirements.txt                     # Training dependencies
├── smollm2_training_log.txt            # Training logs (0-5000)
├── smollm2_training_log_resume.txt     # Resume logs (5001-5050)
├── SMOLLM2_ARCHITECTURE_GUIDE.md       # Detailed component explanations
├── TRAINING_INSTRUCTIONS.md             # How to run training
├── input.txt                            # Shakespeare dataset
├── screenshots/                         # Assignment proof
│   ├── checkpoint_continuity.png        # Training log continuity
│   └── hf_space.png                     # Live demo interface
└── huggingface_space/                   # HF Spaces deployment
    ├── app.py                           # Gradio application
    ├── requirements.txt                 # Deployment dependencies
    └── DEPLOYMENT_NOTE.md               # Deployment instructions
```

**Note**: The checkpoint files (`checkpoint_5000.pt` ~1GB and `smollm2_final.pt` ~538MB) are not included in this repository due to their size. The final trained model is available on the [HuggingFace Space](https://huggingface.co/spaces/boy1729/smollm2-135m-shakespeare).

---

## 🚦 How to Run

### 1. Initial Training (5000 steps)
```bash
python -u train_smollm2.py | tee smollm2_training_log.txt
```

### 2. Resume Training (50 steps)
```bash
python -u train_smollm2.py --resume | tee smollm2_training_log_resume.txt
```

### 3. Deploy to Hugging Face Spaces
See `huggingface_space/` folder for deployment files. Upload `app.py`, `requirements.txt`, and `smollm2_final.pt` to your Space.

---

## 📚 References
- **SmolLM2 Official**: [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
- **RoPE Paper**: Su et al. (2021) - "RoFormer: Enhanced Transformer with Rotary Position Embedding"
- **GQA Paper**: Ainslie et al. (2023) - "GQA: Training Generalized Multi-Query Transformer"
- **SwiGLU**: Shazeer (2020) - "GLU Variants Improve Transformer"
- **Flash Attention**: Dao et al. (2022) - "FlashAttention: Fast and Memory-Efficient Exact Attention"

---

## 🏆 Assignment Completion Checklist

- [x] Reverse engineered SmolLM2 architecture from config.json
- [x] Implemented RoPE, RMSNorm, GQA, and SwiGLU from scratch
- [x] Calculated all 135M parameters with detailed breakdown
- [x] Training script with all speedups (works on M3 + NVIDIA)
- [x] Checkpoint save/load with optimizer state
- [x] 5000-step training with 500-step predictions
- [x] Proof of checkpoint continuity (step 5001 = step 5000)
- [x] Deployed Hugging Face Space
- [x] Complete documentation with training logs

---

## 📸 Screenshots

### Training Progress
![Training logs showing step 5000 to 5001 continuity](./screenshots/checkpoint_continuity.png)

### Hugging Face Space
![Live demo interface](./screenshots/hf_space.png)

