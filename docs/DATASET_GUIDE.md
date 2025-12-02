# Dataset Preparation Guide for LoRA Training

Complete guide for preparing high-quality datasets for different LoRA types.

## Table of Contents

- [General Principles](#general-principles)
- [Directory Structure](#directory-structure)
- [Image Requirements](#image-requirements)
- [Dataset by LoRA Type](#dataset-by-lora-type)
- [Video Dataset Preparation](#video-dataset-preparation)
- [Quality Checklist](#quality-checklist)
- [Common Mistakes](#common-mistakes)

---

## General Principles

### The Three Rules of Good Datasets

1. **Quality over Quantity**
   - 20 excellent images beat 100 mediocre ones
   - Sharp, well-lit, high-resolution sources
   - No watermarks, artifacts, or compression noise

2. **Consistency in Target, Variety in Context**
   - Keep your subject/concept consistent
   - Vary everything else (backgrounds, lighting, angles)
   - This teaches the model WHAT to learn vs what to ignore

3. **Accurate Captions**
   - Describe what's actually in the image
   - Use trigger word consistently
   - Match caption detail to image content

---

## Directory Structure

### Standard Structure

```
dataset/
└── [repeats]_[trigger]/
    ├── image_001.jpg
    ├── image_001.txt
    ├── image_002.png
    ├── image_002.txt
    └── ...
```

### Understanding Repeats

The number prefix controls how many times each image is seen per epoch:
- `40_sks_person` = Each image seen 40 times per epoch
- Higher repeats = More emphasis on that concept

**Guidelines:**
| Dataset Size | Recommended Repeats |
|--------------|---------------------|
| 10-20 images | 40-50 |
| 20-40 images | 30-40 |
| 40-100 images | 20-30 |
| 100+ images | 10-20 |

### Multiple Concept Training

```
dataset/
├── 40_sks_person/        # Face concept
│   ├── face_001.jpg
│   └── face_001.txt
├── 30_hat_accessory/     # Clothing concept
│   ├── hat_001.jpg
│   └── hat_001.txt
└── 20_style_anime/       # Style concept
    ├── style_001.jpg
    └── style_001.txt
```

---

## Image Requirements

### Resolution Requirements

| Model | Minimum | Recommended | Maximum |
|-------|---------|-------------|---------|
| FLUX | 512×512 | 1024×1024 | 2048×2048 |
| SDXL | 512×512 | 1024×1024 | 1536×1536 |
| WAN 2.2 | 384×384 | 512×512 | 768×768 |

### Aspect Ratios

Training supports various aspect ratios via bucketing:

**Common buckets:**
- 1:1 (square): 1024×1024, 768×768
- 3:4 (portrait): 768×1024, 576×768
- 4:3 (landscape): 1024×768, 768×576
- 9:16 (phone): 576×1024
- 16:9 (wide): 1024×576

**Tip:** Include a mix of aspect ratios matching your intended use case.

### File Formats

| Format | Recommended | Notes |
|--------|-------------|-------|
| PNG | ✅ Best | Lossless, preserves quality |
| JPEG | ✅ Good | Use quality 95+ |
| WebP | ✅ Good | Efficient, quality preserved |
| BMP | ⚠️ Okay | Large files, no advantage |
| GIF | ❌ Avoid | Limited colors |
| TIFF | ❌ Avoid | Often unsupported |

### Image Quality Checklist

- [ ] Sharp focus (especially on subject)
- [ ] Good lighting (not too dark/bright)
- [ ] No visible compression artifacts
- [ ] No watermarks or text overlays
- [ ] Subject clearly visible
- [ ] Minimum 512px on shortest side
- [ ] No heavy filters or post-processing

---

## Dataset by LoRA Type

### Face/Identity LoRA

**Goal:** Capture unique facial features for consistent reproduction

**Quantity:** 20-50 images

**Required variety:**
- [ ] Multiple angles (front, 3/4, profile)
- [ ] Various expressions (neutral, smile, serious)
- [ ] Different lighting (natural, studio, indoor)
- [ ] Some with/without glasses (if applicable)
- [ ] Various distances (close-up, portrait, half-body)

**Image distribution:**
```
10-15 images: Portrait/headshot (primary)
5-10 images: 3/4 and profile angles
5-10 images: Half-body showing upper torso
3-5 images: Different expressions
2-3 images: Different lighting conditions
```

**What to include:**
- Clear, sharp face photos
- Even lighting on face
- Hair visible and styled consistently OR varied
- Eyes visible (not hidden by sunglasses constantly)

**What to avoid:**
- Heavy makeup that changes appearance
- Extreme angles (looking straight up/down)
- Motion blur
- Obscured faces (hands covering, etc.)

### Anime Style LoRA

**Goal:** Capture artistic style elements for transfer

**Quantity:** 30-60 images

**Required variety:**
- [ ] Different subjects (characters, scenes, objects)
- [ ] Various compositions
- [ ] Range of complexity
- [ ] Consistent style elements throughout

**Style elements to keep consistent:**
- Line work (thickness, cleanliness)
- Color palette
- Shading technique
- Eye style
- Overall aesthetic

**What to vary:**
- Subject matter (but same style)
- Composition
- Background complexity
- Character poses

### Product Placement LoRA

**Goal:** Teach consistent product appearance

**Quantity:** 15-35 images

**Required shots:**
```
5-8 images: Product only (white background, various angles)
5-8 images: Product in context (on desk, in use)
3-5 images: Product with people (lifestyle)
2-4 images: Detail shots (close-ups of features)
```

**Angles needed:**
- Front view
- Side view (both sides)
- 3/4 view
- Top-down
- Detail/macro shots

**What to include:**
- Consistent product (same model/color)
- Professional lighting
- Various contexts/uses
- Scale reference (with hands/objects)

### Clothing/Accessory LoRA

**Goal:** Teach specific item that transfers to any wearer

**Quantity:** 20-45 images

**Critical requirement:** VARY THE WEARER

```
Example for Hat LoRA:
- 5 images: Young man wearing hat
- 5 images: Young woman wearing hat
- 5 images: Older man wearing hat
- 5 images: Older woman wearing hat
- 3-5 images: Hat only (product shot)
- 2-3 images: Different ethnicities wearing hat
```

**What to keep consistent:**
- The item itself (same hat, same jacket)
- Key identifying features

**What to vary:**
- Who wears it (age, gender, ethnicity)
- Setting/background
- Other clothing
- Lighting conditions

### Action Pose LoRA

**Goal:** Teach a motion/pose that applies to any subject

**Quantity:** 20-40 images per action

**Critical requirement:** VARY THE SUBJECT

```
Example for "Jumping" LoRA:
- Images of children jumping
- Images of adults jumping  
- Images of elderly people jumping
- Athletes jumping
- Casual jumps
- Different angles (front, side, 3/4)
```

**What to keep consistent:**
- The action/pose itself
- Phase of action (all mid-jump, not some start/end)

**What to vary:**
- Who performs the action
- Clothing
- Setting
- Angle

**Tips:**
- Stock photo sites are excellent sources
- Search "[action] + stock photo"
- Look for clear, sharp captures

---

## Video Dataset Preparation

### For WAN 2.2 Video LoRAs

**Format Options:**

1. **Direct video files:**
   ```
   dataset/
   └── 20_motion_walk/
       ├── clip_001.mp4
       ├── clip_001.txt
       └── ...
   ```

2. **Frame sequences:**
   ```
   dataset/
   └── 20_motion_walk/
       ├── clip_001/
       │   ├── frame_0000.png
       │   ├── frame_0001.png
       │   └── ... (16-32 frames)
       ├── clip_001.txt
       └── ...
   ```

### Video Specifications

| Parameter | Recommended |
|-----------|-------------|
| Duration | 2-4 seconds |
| Frame rate | 8-16 fps |
| Resolution | 512×512 |
| Frames | 16-32 |
| Format | MP4 (H.264) |

### Extracting Frames

```bash
# Single video
ffmpeg -i input.mp4 \
    -vf "fps=8,scale=512:512:force_original_aspect_ratio=decrease,pad=512:512:(ow-iw)/2:(oh-ih)/2" \
    -frames:v 16 \
    output/frame_%04d.png

# Batch processing
for video in *.mp4; do
    name="${video%.mp4}"
    mkdir -p "frames/$name"
    ffmpeg -i "$video" \
        -vf "fps=8,scale=512:512" \
        -frames:v 16 \
        "frames/$name/frame_%04d.png"
done
```

### Video Quality Requirements

- Stable (no camera shake unless intentional)
- Clear subjects
- Consistent lighting throughout clip
- No cuts/transitions within clip
- Motion clearly visible

---

## Quality Checklist

### Before Training Checklist

**Dataset Structure:**
- [ ] Correct directory structure (`repeats_trigger/`)
- [ ] All images have matching `.txt` caption files
- [ ] No empty caption files
- [ ] Trigger word in all captions

**Image Quality:**
- [ ] All images minimum 512×512
- [ ] No corrupted files
- [ ] No duplicates (or intentional duplicates)
- [ ] Consistent subject across dataset

**Caption Quality:**
- [ ] Trigger word at start of captions
- [ ] Captions describe actual image content
- [ ] Appropriate detail level for model type
- [ ] No copy-paste errors

### Quick Validation Script

```bash
#!/bin/bash
# Validate dataset structure

DATASET_DIR="./dataset"

echo "Checking dataset: $DATASET_DIR"

# Check for images without captions
for img in "$DATASET_DIR"/*/*.{jpg,jpeg,png,webp}; do
    [ -f "$img" ] || continue
    txt="${img%.*}.txt"
    if [ ! -f "$txt" ]; then
        echo "Missing caption: $img"
    fi
done

# Check for empty captions
find "$DATASET_DIR" -name "*.txt" -empty -print

# Check image count
echo "Image count: $(find "$DATASET_DIR" -type f \( -name "*.jpg" -o -name "*.png" -o -name "*.webp" \) | wc -l)"

# Check trigger word presence
TRIGGER="sks_person"  # Change this
echo "Captions with trigger: $(grep -r "$TRIGGER" "$DATASET_DIR" | wc -l)"
```

---

## Common Mistakes

### ❌ Too Few Images
**Problem:** Dataset has only 5-10 images
**Result:** Overfitting, LoRA only reproduces training images
**Fix:** Add more diverse images (minimum 15-20)

### ❌ Too Many Similar Images
**Problem:** 50 images but all very similar
**Result:** Poor generalization
**Fix:** Ensure variety in angles, lighting, context

### ❌ Inconsistent Trigger Word
**Problem:** 
```
image_01.txt: sks_person, portrait...
image_02.txt: SKS_Person, photo...
image_03.txt: a photo of sks person...
```
**Fix:** Use exact same trigger format everywhere

### ❌ Wrong Directory Structure
**Problem:** 
```
dataset/
├── image_01.jpg  # Wrong! No trigger folder
└── image_01.txt
```
**Fix:** 
```
dataset/
└── 40_trigger/
    ├── image_01.jpg
    └── image_01.txt
```

### ❌ Captions Don't Match Images
**Problem:** Copy-pasted caption that doesn't describe the specific image
**Fix:** Each caption must describe its specific image

### ❌ Including Watermarked Images
**Problem:** Training on watermarked stock photos
**Result:** LoRA learns to add watermarks
**Fix:** Use only clean images or remove watermarks

### ❌ Mixing Different Concepts
**Problem:** Face LoRA dataset includes photos where face is barely visible
**Fix:** Each image should clearly show the target concept

### ❌ Low Resolution Upscaling
**Problem:** Upscaling 256px images to 1024px
**Result:** Blurry, low-quality LoRA
**Fix:** Use natively high-resolution source images
