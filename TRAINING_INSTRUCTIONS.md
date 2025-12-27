# SmolLM2 Training Instructions

## Quick Start

### Step 1: Train for 5000 Steps
```bash
python -u train_smollm2.py | tee smollm2_training_log.txt
```

This will:
- Train for 5000 steps
- Generate samples every 500 steps
- Save checkpoint at step 5000 as `checkpoint_5000.pt`
- Log everything to `smollm2_training_log.txt`

**Expected time**:
- M3 Max: 2-3 hours
- Colab T4: 30-60 minutes

### Step 2: Resume for 50 More Steps
```bash
python -u train_smollm2.py --resume | tee smollm2_training_log_resume.txt
```

This will:
- Load `checkpoint_5000.pt`
- Continue from step 5001
- Train for 50 more steps (to 5050)
- Save final model as `smollm2_final.pt`

**CRITICAL**: The loss at step 5001 should be nearly identical to step 5000. This proves the checkpoint saved optimizer state correctly.

---

## What the Script Does

### All Speedups Included

**Universal (M3 + NVIDIA)**:
1. `F.scaled_dot_product_attention` - Flash Attention in GQA
2. `torch.autocast(dtype=torch.bfloat16)` - Mixed Precision
3. Weight Tying - embed_tokens and lm_head share weights
4. Gradient Clipping - norm clipped at 1.0
5. Cosine LR Schedule - warmup 100 steps, decay to 10% of max
6. Fused AdamW - faster optimizer (if available)

**NVIDIA Only** (auto-detected):
1. `torch.compile(model)` - JIT compilation
2. `torch.set_float32_matmul_precision('high')` - TF32 mode
3. `torch.backends.cudnn.benchmark = True` - Auto-tuning

**M3 Max Only** (auto-detected):
1. `device = "mps"` - Metal Performance Shaders
2. `torch.mps.synchronize()` - Accurate timing

---

## Files Generated

After training, you will have:
- `smollm2_training_log.txt` - Full logs from steps 0-5000
- `checkpoint_5000.pt` - Complete training state at step 5000
- `smollm2_training_log_resume.txt` - Logs from steps 5001-5050
- `smollm2_final.pt` - Final model weights

---

## Checkpoint Structure

The checkpoint saves:
```python
{
    'step': 5000,
    'model_state_dict': {...},      # Model weights
    'optimizer_state_dict': {...},   # AdamW momentum & variance
    'scheduler_state_dict': {...},   # LR scheduler state
    'rng_state': {...},             # Random number generator state
    'loss': 2.xxx                   # Last loss value
}
```

This ensures step 5001 continues EXACTLY where 5000 left off.

---

## Expected Output Log Format

```
step     0 | loss: 10.902340 | lr: 3.00e-06 | norm: 1.2345 | dt: 450.20ms
step    10 | loss: 10.534210 | lr: 3.30e-05 | norm: 1.1234 | dt: 445.15ms
...
step   500 | loss: 6.543210 | lr: 2.99e-04 | norm: 2.3456 | dt: 442.30ms

======================================================================
Sample generation at step 500:
ROMEO:
[Generated text will appear here]
======================================================================

...
step  4990 | loss: 1.654321 | lr: 5.20e-05 | norm: 0.8765 | dt: 440.10ms

Checkpoint saved to checkpoint_5000.pt

======================================================================
CHECKPOINT SAVED AT STEP 5000
======================================================================
```

---

## GitHub Submission Checklist

Your repository should contain:
- [ ] `smollm2_model.py` - The architecture
- [ ] `train_smollm2.py` - The training script
- [ ] `smollm2_training_log.txt` - Logs showing 0→5000
- [ ] `smollm2_training_log_resume.txt` - Logs showing 5001→5050
- [ ] `SMOLLM2_ARCHITECTURE_GUIDE.md` - Architecture explanations
- [ ] `README.md` - Overview with parameter calculations
- [ ] `app.py` - Gradio app for Hugging Face Spaces
- [ ] `requirements.txt` - Dependencies

---

## Troubleshooting

**If training is too slow on M3**:
- Reduce batch size to B=4 (will take longer but use less memory)
- Reduce sequence length to T=128

**If you run out of memory**:
- The 135M model should fit on M3 Max with 36GB RAM
- On Colab, use T4 (16GB) or A100 (40GB)

**If checkpoint resume shows loss spike**:
- Verify `checkpoint_5000.pt` exists
- Check that optimizer_state_dict was saved correctly
- Ensure RNG state was saved

