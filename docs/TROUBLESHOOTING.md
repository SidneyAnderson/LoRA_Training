# LoRA Training Troubleshooting Guide

Comprehensive debugging guide for common issues in LoRA training.

## Table of Contents

- [CUDA & GPU Issues](#cuda--gpu-issues)
- [Memory Problems](#memory-problems)
- [Training Convergence Issues](#training-convergence-issues)
- [LoRA Quality Issues](#lora-quality-issues)
- [Caption & Dataset Issues](#caption--dataset-issues)
- [Vast.ai Deployment Issues](#vastai-deployment-issues)
- [Model-Specific Issues](#model-specific-issues)

---

## CUDA & GPU Issues

### RTX 5090 Not Detected / CUDA Errors

**Symptom:** 
```
CUDA error: no kernel image is available for execution on the device
RuntimeError: CUDA unknown error
```

**Cause:** RTX 5090 uses sm_120 architecture requiring CUDA 12.8+

**Solution:**
1. Verify CUDA version:
   ```bash
   nvidia-smi  # Check "CUDA Version" in top right
   nvcc --version  # Check toolkit version
   ```

2. Install CUDA 12.8+:
   ```bash
   # Ubuntu
   wget https://developer.download.nvidia.com/compute/cuda/12.8.0/local_installers/cuda_12.8.0_560.35.03_linux.run
   sudo sh cuda_12.8.0_560.35.03_linux.run
   ```

3. Install matching PyTorch:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
   ```

4. Verify:
   ```python
   import torch
   print(torch.cuda.is_available())  # Should be True
   print(torch.cuda.get_device_name(0))  # Should show RTX 5090
   ```

### xFormers Compatibility

**Symptom:**
```
ImportError: cannot import name 'xformers'
xformers not compiled for your GPU
```

**Solution for RTX 5090:**
```bash
# Build xformers from source with sm_120 support
pip uninstall xformers
pip install ninja
pip install -v -U git+https://github.com/facebookresearch/xformers.git@main#egg=xformers
```

### Multiple GPUs Detected But Training Uses Wrong One

**Solution:**
```bash
# Set specific GPU
export CUDA_VISIBLE_DEVICES=0

# Or in Python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
```

---

## Memory Problems

### Out of Memory (OOM) During Training

**Symptom:**
```
CUDA out of memory. Tried to allocate X.XX GiB
torch.cuda.OutOfMemoryError
```

**Solutions (try in order):**

1. **Enable gradient checkpointing:**
   ```yaml
   gradient_checkpointing = true
   ```

2. **Reduce batch size:**
   ```yaml
   train_batch_size = 1
   ```

3. **Increase gradient accumulation (maintains effective batch):**
   ```yaml
   train_batch_size = 1
   gradient_accumulation_steps = 8  # Effective batch = 8
   ```

4. **Reduce network rank:**
   ```yaml
   network_dim = 32  # Down from 64 or 128
   ```

5. **Enable latent caching:**
   ```yaml
   cache_latents = true
   cache_latents_to_disk = true
   ```

6. **Reduce resolution:**
   ```yaml
   resolution = [768, 768]  # Down from 1024
   ```

7. **Use memory-efficient attention:**
   ```bash
   pip install xformers
   # Add to training args
   --xformers
   ```

### Memory Fragmentation

**Symptom:** OOM errors that don't make sense given available VRAM

**Solution:**
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

### Slow Training Due to Disk Caching

**Symptom:** Training runs but is very slow with disk activity

**Solution:**
- Use SSD/NVMe for cache directory
- Increase system RAM
- Pre-cache latents before training:
  ```bash
  python cache_latents.py --config your_config.yaml
  ```

---

## Training Convergence Issues

### Loss Not Decreasing

**Symptom:** Loss stays flat or increases over training

**Possible causes & solutions:**

1. **Learning rate too low:**
   ```yaml
   # For Prodigy optimizer, ensure multiplier is reasonable
   learning_rate = 1.0  # Prodigy auto-adjusts
   # For AdamW
   learning_rate = 1e-4  # Try increasing to 5e-4
   ```

2. **Captions don't match images:**
   - Review captions manually
   - Ensure trigger word is present
   - Check for copy-paste errors

3. **Dataset too small:**
   - Minimum 10-15 images for face
   - More diversity = better learning

4. **Wrong optimizer settings:**
   ```yaml
   # Prodigy recommended settings
   optimizer_args = [
       "decouple=True",
       "weight_decay=0.01",
       "d_coef=2.0"
   ]
   ```

### Loss Decreasing But LoRA Doesn't Work

**Symptom:** Training looks successful but LoRA has no effect

**Possible causes & solutions:**

1. **Alpha/rank mismatch:**
   ```yaml
   network_dim = 64
   network_alpha = 32  # Should be dim/2 or equal to dim
   ```

2. **Not training the right layers:**
   ```yaml
   # For FLUX, ensure you're training transformer
   network_train_unet_only = false  # Try true/false
   ```

3. **Trigger word issues:**
   - Check trigger word matches captions exactly
   - Case sensitive: `sks_person` ≠ `Sks_person`

### Overfitting

**Symptom:** 
- LoRA only reproduces training images exactly
- Doesn't generalize to new prompts
- "Deep fried" or distorted outputs

**Solutions:**

1. **Add regularization:**
   ```yaml
   network_dropout = 0.1  # Add dropout
   noise_offset = 0.0357  # Add noise offset
   ```

2. **Reduce training:**
   ```yaml
   max_train_steps = 1000  # Reduce from 2000+
   ```

3. **Reduce rank:**
   ```yaml
   network_dim = 32  # Down from 64/128
   ```

4. **Increase dataset diversity:**
   - More varied backgrounds
   - Different lighting conditions
   - Various poses/expressions

5. **Use learning rate scheduler:**
   ```yaml
   lr_scheduler = "cosine"
   ```

### Weight Stagnation

**Symptom:** Weights stop changing mid-training

**Solutions:**

1. **Check optimizer state:**
   ```yaml
   # For Prodigy, adjust growth rate
   optimizer_args = ["growth_rate=1.02"]
   ```

2. **Increase learning rate:**
   ```yaml
   learning_rate = 1.5  # Up from 1.0 for Prodigy
   ```

3. **Reset optimizer if resuming:**
   - Don't resume from checkpoint
   - Start fresh with adjusted settings

---

## LoRA Quality Issues

### LoRA Produces Distorted Faces

**Possible causes:**

1. **Dataset quality issues:**
   - Blurry or low-resolution source images
   - Inconsistent face angles
   - Poor lighting in training images

2. **Training too long:**
   - Reduce steps
   - Add early stopping

3. **Rank too high:**
   - Lower to 32-48 for faces

**Solutions:**
- Use higher quality source images (min 512px face size)
- Include varied but clear angles
- Stop training earlier (check samples)

### Style LoRA Bleeds Into Subject

**Symptom:** Style LoRA also changes subject identity

**Solutions:**

1. **Increase dropout:**
   ```yaml
   network_dropout = 0.15
   ```

2. **Train only transformer:**
   ```yaml
   network_train_unet_only = true
   ```

3. **Use diverse subjects in training:**
   - Different people/characters with same style
   - Various scene types

### Clothing LoRA Changes Wearer's Face

**Symptom:** Clothing LoRA makes everyone look similar

**Cause:** Not enough variety in who wears the item

**Solutions:**
- Include 10+ different people wearing the item
- Vary age, gender, ethnicity of wearers
- Include product-only shots

### Action Poses Look Stiff

**Solutions:**
1. Use images capturing mid-action (not start/end)
2. Include motion blur examples (some)
3. Add dynamic descriptors to captions
4. Use higher noise_offset:
   ```yaml
   noise_offset = 0.05
   ```

---

## Caption & Dataset Issues

### Automated Captions Are Wrong

**Symptom:** BLIP/Florence generates incorrect descriptions

**Solutions:**

1. **Use interactive review:**
   ```bash
   python caption_generator.py --input ./dataset --method review --interactive
   ```

2. **Try different captioning method:**
   ```bash
   # More detailed
   python caption_generator.py --method florence2 --detail high
   
   # For anime
   python caption_generator.py --method wd_tagger
   ```

3. **Manual captioning for critical datasets:**
   - Worth the time for <30 images

### Trigger Word Not Activating

**Symptoms:**
- LoRA has no effect
- Need very high LoRA strength

**Solutions:**

1. **Check caption consistency:**
   ```bash
   grep -r "your_trigger" ./dataset/
   ```
   Ensure trigger appears in ALL caption files

2. **Check for typos:**
   - `sks_person` vs `sks_Person` (case matters)
   - No extra spaces

3. **Trigger position:**
   - Put trigger at START of caption
   - `sks_person, ...` not `a photo of sks_person`

### Images Not Loading During Training

**Symptom:**
```
Found 0 images
No training data found
```

**Solutions:**

1. **Check directory structure:**
   ```
   dataset/
   └── 40_trigger/   # Must have number_prefix
       ├── image.jpg
       └── image.txt
   ```

2. **Check file extensions:**
   - Lowercase: `.jpg` not `.JPG`
   - Supported: jpg, jpeg, png, webp

3. **Check permissions:**
   ```bash
   chmod -R 755 ./dataset/
   ```

---

## Vast.ai Deployment Issues

### Instance Won't Start

**Solutions:**
1. Try different instance (some have hardware issues)
2. Check bid price isn't too low
3. Verify disk space request isn't excessive

### SSH Connection Refused

**Solutions:**
1. Wait 2-3 minutes after instance shows "running"
2. Check security group allows SSH
3. Try different SSH client

### Models Fail to Download

**Symptom:**
```
Connection timeout
401 Unauthorized
```

**Solutions:**

1. **Set HuggingFace token:**
   ```bash
   export HF_TOKEN=your_token_here
   huggingface-cli login
   ```

2. **Accept model terms:**
   - Visit model page on HuggingFace
   - Accept terms of use

3. **Use manual download:**
   - Download locally, upload via SCP

### Training Crashes Mid-Run

**Solutions:**

1. **Enable checkpointing:**
   ```yaml
   save_every_n_steps = 200
   ```

2. **Use tmux/screen:**
   ```bash
   tmux new -s training
   # Run training
   # Ctrl+B, D to detach
   # tmux attach -t training to reconnect
   ```

3. **Check instance isn't preemptible:**
   - Avoid "interruptible" instances for long training

---

## Model-Specific Issues

### FLUX: T5 Encoder Errors

**Symptom:**
```
T5 encoder not found
Tokenizer error
```

**Solutions:**
1. Download full T5XXL:
   ```yaml
   t5xxl = "models/t5xxl_fp16.safetensors"
   ```

2. Ensure sentencepiece installed:
   ```bash
   pip install sentencepiece protobuf
   ```

### SDXL: VAE Produces Gray Images

**Solution:**
```yaml
vae = "madebyollin/sdxl-vae-fp16-fix"
```

### WAN 2.2: Temporal Flickering

**Solutions:**
1. Lower learning rate
2. Increase training steps
3. Ensure consistent frame rates in dataset
4. Add temporal smoothness loss if available

### Pony: Wrong Style Despite Correct Tags

**Solution:**
- Include quality tags:
  ```
  score_9, score_8_up, source_anime, ...
  ```
- Check model version matches training method

---

## Quick Diagnostic Checklist

When training fails, check in order:

1. [ ] GPU detected? `nvidia-smi`
2. [ ] CUDA version compatible? `nvcc --version`
3. [ ] PyTorch sees GPU? `python -c "import torch; print(torch.cuda.is_available())"`
4. [ ] Dataset found? Check training output for image count
5. [ ] Captions present? Check for `.txt` files
6. [ ] Trigger word consistent? `grep` across captions
7. [ ] Loss decreasing? Monitor training output
8. [ ] Samples improving? Check sample outputs
9. [ ] Not OOM? Monitor VRAM with `nvidia-smi -l 1`
10. [ ] Checkpoints saving? Check output directory
