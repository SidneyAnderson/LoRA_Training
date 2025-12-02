# LoRA Training Suite for FLUX & SDXL

A comprehensive toolkit for training LoRA models focused on face likeness, anime styles, product placement, clothing/accessories, and action poses.

## 📋 Table of Contents

- [Overview](#overview)
- [System Requirements](#system-requirements)
- [Quick Start](#quick-start)
- [Training Configurations](#training-configurations)
- [Caption Generation](#caption-generation)
- [Cloud Training (Vast.ai)](#cloud-training-vastai)
- [LoRA Merging & Optimization](#lora-merging--optimization)
- [Troubleshooting](#troubleshooting)

---

## Overview

This suite provides everything needed to train high-quality LoRA models:

| LoRA Type | Use Case | Recommended Model |
|-----------|----------|-------------------|
| Face Likeness | Personal identity preservation | FLUX |
| Anime Style | Stylized character rendering | SDXL (Pony) or FLUX |
| Product Placement | Brand/product consistency | FLUX |
| Clothing/Accessories | Specific items (hats, outfits) | FLUX or SDXL |
| Action Poses | Positions (jumping, running, sitting) | FLUX |
| **Video Motion** | Movement patterns in video | WAN 2.2 |
| **Video Character** | Character consistency in video | WAN 2.2 |
| **Camera Motion** | Pan, zoom, dolly movements | WAN 2.2 |

---

## System Requirements

### Local Training (RTX 5090)

- **GPU:** NVIDIA RTX 5090 (32GB VRAM)
- **CUDA:** 12.8+ (sm_120 architecture)
- **RAM:** 64GB recommended
- **Storage:** 100GB+ SSD

### Cloud Training (Vast.ai)

- **GPU:** A100/H100/H200 (40GB+ VRAM)
- **CUDA:** 12.1+ pre-installed
- **Storage:** 50GB+ instance storage

---

## Quick Start

### Local Setup (RTX 5090)

```bash
# Clone and setup
git clone https://github.com/kohya-ss/sd-scripts.git
cd sd-scripts
chmod +x ../scripts/install_rtx5090.sh
../scripts/install_rtx5090.sh

# Prepare dataset
python ../scripts/prepare_dataset.py \
    --input ~/my_photos \
    --output ~/dataset \
    --model flux \
    --trigger my_trigger

# Generate captions
python ../scripts/caption_generator.py \
    --input ~/dataset \
    --method blip2 \
    --trigger my_trigger

# Train
python ../scripts/train_lora.py \
    --model flux \
    --config ../configs/flux_face_lora.yaml
```

### Cloud Setup (Vast.ai)

```bash
# Upload and run provisioning script
./scripts/vastai_provision.sh

# Or one-liner after SSH:
curl -s https://your-repo/vastai_provision.sh | bash
```

---

## Training Configurations

### Available Configs

| Config File | Purpose | Rank | Steps |
|------------|---------|------|-------|
| `flux_face_lora.yaml` | Face/identity LoRA | 64 | 1500-3000 |
| `flux_anime_style.yaml` | Anime rendering style | 32 | 800-1500 |
| `flux_product_placement.yaml` | Product consistency | 48 | 1000-2000 |
| `flux_clothing_accessory.yaml` | Clothing/hat items | 32-48 | 800-1500 |
| `flux_action_pose.yaml` | Positions (jump/run/sit) | 48 | 1000-1500 |
| `flux_nsfw_lora.yaml` | FLUX explicit content | 64 | 1500-2000 |
| `sdxl_face_lora.yaml` | SDXL face training | 32-64 | 1000-2000 |
| `sdxl_anime_pony.yaml` | Pony SDXL anime style | 32 | 800-1500 |
| `pony_nsfw_lora.yaml` | Pony SDXL explicit | 48 | 1000-1500 |
| `wan22_video_lora.yaml` | WAN 2.2 video LoRA | 32 | 600-1000 |
| `wan22_nsfw_lora.yaml` | WAN 2.2 explicit video | 32 | 600-1000 |

### Config Selection Guide

**Face Likeness:**
- Use `flux_face_lora.yaml` for photorealistic results
- 20-50 images, varied angles/expressions/lighting

**Anime Style:**
- Use `flux_anime_style.yaml` for FLUX-based anime
- Use `sdxl_anime_pony.yaml` for Pony SDXL (booru tags)
- 30-50 reference images of desired style

**Product Placement:**
- Use `flux_product_placement.yaml`
- 15-30 product images, various angles/contexts

**Clothing/Accessories (Hats, Outfits):**
- Use `flux_clothing_accessory.yaml`
- 20-40 images of the item on different subjects
- Critical: Vary the wearer while keeping item consistent

**Action Poses:**
- Use `flux_action_pose.yaml`
- 20-40 images per action type
- Mix different subjects performing same action

**Video LoRAs (WAN 2.2):**
- Use `wan22_video_lora.yaml`
- Requires 40GB+ VRAM (A100/H100 recommended)
- 15-40 video clips, 2-4 seconds each
- See `docs/WAN22_VIDEO_GUIDE.md` for complete details

**NSFW Content:**
- Use `flux_nsfw_lora.yaml` for photorealistic explicit content on FLUX
- Use `pony_nsfw_lora.yaml` for anime explicit content on Pony SDXL
- Use `wan22_nsfw_lora.yaml` for explicit video on WAN 2.2
- See `docs/NSFW_CAPTION_GUIDE.md` for captioning explicit content
- Use `scripts/nsfw_caption_generator.py` for NSFW-aware auto-captioning

---

## Caption Generation

### Overview

High-quality captions are essential for effective LoRA training. This suite includes automated captioning tools.

### Methods Available

| Method | Best For | Speed | Quality |
|--------|----------|-------|---------|
| BLIP-2 | General purpose | Fast | Good |
| Florence-2 | Detailed descriptions | Medium | Excellent |
| CogVLM | Complex scenes | Slow | Excellent |
| WD Tagger | Anime/booru tags | Fast | Good (tags) |
| Manual + AI Assist | Maximum control | Slow | Best |

### Usage

```bash
# BLIP-2 (recommended for most cases)
python scripts/caption_generator.py \
    --input ./dataset \
    --method blip2 \
    --trigger "sks_person"

# Florence-2 (detailed natural language)
python scripts/caption_generator.py \
    --input ./dataset \
    --method florence2 \
    --trigger "sks_person" \
    --detail high

# WD Tagger (for SDXL/Pony anime)
python scripts/caption_generator.py \
    --input ./dataset \
    --method wd_tagger \
    --trigger "sks_character" \
    --format tags

# Manual refinement after auto-generation
python scripts/caption_generator.py \
    --input ./dataset \
    --method review \
    --interactive
```

### Caption Format Guidelines

**FLUX (Natural Language):**
```
sks_person, a portrait photo of a woman with brown hair and hazel eyes, 
wearing a blue blazer, professional studio lighting, neutral background
```

**SDXL/Pony (Tag-Based):**
```
sks_character, 1girl, brown_hair, hazel_eyes, blue_blazer, portrait, 
looking_at_viewer, neutral_background, photorealistic
```

See `docs/CAPTION_GUIDE.md` for comprehensive captioning strategies.

---

## Cloud Training (Vast.ai)

### Why Vast.ai?

- Cost-effective A100/H100 rentals
- Pay-per-use (no minimum commitments)
- Direct SSH access
- Flexible storage options

### Quick Deployment

1. **Create Vast.ai Account:** https://vast.ai
2. **Select Instance:**
   - Search for: `A100 80GB` or `H100`
   - Image: `pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel`
   - Storage: 50GB minimum
3. **Run Provisioning:**
   ```bash
   # After SSH connection
   wget -qO- https://your-repo/vastai_provision.sh | bash
   ```
4. **Upload Dataset:**
   ```bash
   scp -r ./dataset user@instance:/workspace/dataset
   ```
5. **Start Training:**
   ```bash
   cd /workspace/sd-scripts
   python scripts/train_lora.py --config configs/flux_face_lora.yaml
   ```

### Cost Estimates

| GPU | VRAM | ~Cost/hr | Face LoRA (2hr) | Anime Style (1hr) |
|-----|------|----------|-----------------|-------------------|
| A100 40GB | 40GB | $0.80-1.50 | $1.60-3.00 | $0.80-1.50 |
| A100 80GB | 80GB | $1.50-2.50 | $3.00-5.00 | $1.50-2.50 |
| H100 | 80GB | $2.50-4.00 | $5.00-8.00 | $2.50-4.00 |

---

## LoRA Merging & Optimization

### Overview

Merge multiple LoRAs to combine capabilities or optimize a trained LoRA for better performance.

### Merging Methods

#### 1. Simple Addition (Weighted Sum)
Combines LoRAs by adding their weights with specified ratios.

```bash
python scripts/lora_merger.py \
    --method add \
    --loras face_lora.safetensors:0.7 style_lora.safetensors:0.3 \
    --output merged_lora.safetensors
```

**How it works:**
- Each LoRA's delta weights are multiplied by their ratio
- Results are summed element-wise
- Formula: `merged = (A * weight_A) + (B * weight_B)`

#### 2. SVD Merge (Singular Value Decomposition)
Re-decomposes merged weights for cleaner results.

```bash
python scripts/lora_merger.py \
    --method svd \
    --loras lora_a.safetensors:0.6 lora_b.safetensors:0.4 \
    --output merged_svd.safetensors \
    --new_rank 64
```

**How it works:**
1. Merges LoRA weights via addition
2. Reconstructs full weight matrices
3. Applies SVD to re-factor into new LoRA structure
4. Truncates to specified rank

#### 3. TIES Merge (Task Interference Elimination)
Advanced method that reduces interference between LoRAs.

```bash
python scripts/lora_merger.py \
    --method ties \
    --loras lora_a.safetensors lora_b.safetensors lora_c.safetensors \
    --output merged_ties.safetensors \
    --density 0.7
```

**How it works:**
1. Identifies conflicting weight updates
2. Trims small magnitude changes
3. Resolves sign conflicts via voting
4. Merges remaining aligned updates

### Optimization Techniques

#### Rank Reduction
Reduce LoRA size while preserving quality:

```bash
python scripts/lora_optimizer.py \
    --input large_lora.safetensors \
    --output optimized_lora.safetensors \
    --target_rank 32 \
    --method svd_truncate
```

#### Weight Pruning
Remove low-impact weights:

```bash
python scripts/lora_optimizer.py \
    --input lora.safetensors \
    --output pruned_lora.safetensors \
    --prune_ratio 0.2
```

See `docs/LORA_MERGING_GUIDE.md` for detailed explanations and advanced techniques.

---

## Troubleshooting

See `docs/TROUBLESHOOTING.md` for comprehensive debugging guides covering:

- CUDA/GPU compatibility issues
- Memory optimization strategies
- Training convergence problems
- Caption quality issues
- Vast.ai deployment problems

---

## 📁 Directory Structure

```
lora-training-suite/
├── README.md                          # This file
├── configs/
│   ├── flux_face_lora.yaml            # Face/identity (FLUX)
│   ├── flux_anime_style.yaml          # Anime style (FLUX)
│   ├── flux_product_placement.yaml    # Product consistency
│   ├── flux_clothing_accessory.yaml   # Clothing/hats/accessories
│   ├── flux_action_pose.yaml          # Action poses
│   ├── flux_nsfw_lora.yaml            # FLUX explicit content
│   ├── sdxl_face_lora.yaml            # Face/identity (SDXL)
│   ├── sdxl_anime_pony.yaml           # Pony anime style
│   ├── pony_nsfw_lora.yaml            # Pony explicit content
│   ├── wan22_video_lora.yaml          # WAN 2.2 video LoRA
│   └── wan22_nsfw_lora.yaml           # WAN 2.2 explicit video
├── docs/
│   ├── DATASET_GUIDE.md               # Dataset preparation
│   ├── CAPTION_GUIDE.md               # Captioning strategies
│   ├── NSFW_CAPTION_GUIDE.md          # NSFW captioning guide
│   ├── LORA_MERGING_GUIDE.md          # Merging techniques
│   ├── WAN22_VIDEO_GUIDE.md           # WAN 2.2 video training
│   └── TROUBLESHOOTING.md             # Problem solving
└── scripts/
    ├── install_rtx5090.sh             # Local RTX 5090 setup
    ├── vastai_provision.sh            # Vast.ai cloud setup
    ├── prepare_dataset.py             # Dataset preparation
    ├── caption_generator.py           # Auto-captioning tool
    ├── nsfw_caption_generator.py      # NSFW captioning tool
    ├── train_lora.py                  # Training launcher
    ├── lora_merger.py                 # LoRA merging tool
    └── lora_optimizer.py              # LoRA optimization
```

---

## License

MIT License - Use freely for personal and commercial projects.
"# LoRA_Training" 
