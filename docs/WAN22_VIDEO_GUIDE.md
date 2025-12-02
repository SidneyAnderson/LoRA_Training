# WAN 2.2 Video LoRA Training Guide

Complete guide for training video LoRAs using WAN 2.2 (Wan-AI's text-to-video model).

## Table of Contents

- [Overview](#overview)
- [Hardware Requirements](#hardware-requirements)
- [Video LoRA Types](#video-lora-types)
- [Dataset Preparation](#dataset-preparation)
- [Captioning for Video](#captioning-for-video)
- [Training Configuration](#training-configuration)
- [Cloud Training (Vast.ai)](#cloud-training-vastai)
- [Testing & Inference](#testing--inference)
- [Troubleshooting](#troubleshooting)

---

## Overview

### What is WAN 2.2?

WAN 2.2 is a text-to-video diffusion model from Wan-AI that generates short video clips from text prompts. It supports LoRA training to customize:

- **Motion patterns** - Specific movements like walking, dancing, gestures
- **Character consistency** - Maintain appearance across frames
- **Camera motion** - Pan, zoom, dolly movements
- **Visual styles** - Consistent aesthetic across video

### Key Differences from Image LoRA Training

| Aspect | Image LoRA | Video LoRA |
|--------|-----------|------------|
| Data format | Single images | Video clips or frame sequences |
| Captions | Static descriptions | Motion/temporal descriptions |
| VRAM | 24-32GB | 40-80GB |
| Training time | 1-3 hours | 2-6 hours |
| Batch size | 1-4 | Usually 1 |
| Rank | 32-128 | 16-48 (memory limited) |

---

## Hardware Requirements

### Minimum Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU VRAM | 40GB (A100 40GB) | 80GB (A100 80GB, H100) |
| System RAM | 64GB | 128GB |
| Storage | 100GB SSD | 200GB+ NVMe |
| CUDA | 12.1+ | 12.4+ |

### GPU Compatibility

| GPU | VRAM | Viability |
|-----|------|-----------|
| RTX 5090 | 32GB | Challenging - requires aggressive optimization |
| A100 40GB | 40GB | Minimum viable for WAN 2.2 14B |
| A100 80GB | 80GB | Recommended |
| H100 | 80GB | Optimal |
| H200 | 141GB | Excellent (can increase batch size) |

### RTX 5090 Optimization

If attempting on RTX 5090 (32GB):

```yaml
[training_arguments]
train_batch_size = 1
gradient_accumulation_steps = 8
gradient_checkpointing = true
mixed_precision = "bf16"

[network_arguments]
network_dim = 16                  # Reduced rank
network_train_unet_only = true    # Skip text encoder

[dataset_arguments]
video_length = 8                  # Shorter clips
resolution = [384, 384]           # Lower resolution
```

---

## Video LoRA Types

### 1. Motion LoRAs

Train specific movements that can be applied to any subject.

**Use cases:**
- Walking styles (casual, power walk, runway)
- Dance moves (specific choreography)
- Gestures (waving, pointing, nodding)
- Sports motions (golf swing, tennis serve)

**Dataset requirements:**
- 15-30 video clips of the motion
- Different subjects performing the same motion
- Consistent camera angle preferred
- 2-4 seconds per clip

**Trigger example:** `motion_walk`, `motion_dance`, `motion_wave`

### 2. Character Consistency LoRAs

Maintain a specific character's appearance across video frames.

**Use cases:**
- Personal likeness in video
- Fictional character animation
- Avatar consistency

**Dataset requirements:**
- 10-20 videos of the same person/character
- Various motions and expressions
- Different clothing/settings okay
- Focus on face visibility

**Trigger example:** `sks_person`, `char_name`

### 3. Camera Motion LoRAs

Train specific camera movements.

**Use cases:**
- Cinematic pan shots
- Dolly zoom effects
- Tracking shots
- Crane movements

**Dataset requirements:**
- 20-40 clips with the specific camera motion
- Consistent motion speed/style
- Various subjects/scenes
- Clear motion direction

**Trigger example:** `camera_pan_left`, `camera_dolly_in`, `camera_orbit`

### 4. Video Style LoRAs

Apply consistent visual style across all frames.

**Use cases:**
- Anime rendering
- Cinematic color grading
- Vintage/retro looks
- Artistic effects

**Dataset requirements:**
- 20-40 stylized video clips
- Consistent style across all clips
- Various content/subjects
- Style clearly visible in motion

**Trigger example:** `style_anime`, `style_noir`, `style_vhs`

---

## Dataset Preparation

### Video Format Options

#### Option 1: Direct Video Files

```
dataset/
├── 20_motion_walk/
│   ├── walk_clip_001.mp4
│   ├── walk_clip_001.txt
│   ├── walk_clip_002.mp4
│   ├── walk_clip_002.txt
│   └── ...
```

**Supported formats:** MP4 (H.264), WebM, MOV
**Recommended:** MP4 with H.264 codec

#### Option 2: Frame Sequences

```
dataset/
├── 20_motion_walk/
│   ├── clip_001/
│   │   ├── frame_0000.png
│   │   ├── frame_0001.png
│   │   ├── frame_0002.png
│   │   └── ... (16-32 frames)
│   ├── clip_001.txt
│   ├── clip_002/
│   │   └── ...
│   └── clip_002.txt
```

### Video Specifications

| Parameter | Recommended | Range |
|-----------|-------------|-------|
| Duration | 2-4 seconds | 1-8 seconds |
| Frame rate | 8-16 fps | 8-30 fps |
| Resolution | 512×512 | 384×384 to 768×768 |
| Frames | 16-32 | 8-64 |
| Format | MP4 (H.264) | MP4, WebM |

### Extracting Frames from Video

```bash
# Extract 16 frames at 8fps from a video
ffmpeg -i input.mp4 -vf "fps=8,scale=512:512" -frames:v 16 output/frame_%04d.png

# Batch extract from multiple videos
for video in *.mp4; do
    name="${video%.mp4}"
    mkdir -p "frames/$name"
    ffmpeg -i "$video" -vf "fps=8,scale=512:512" -frames:v 16 "frames/$name/frame_%04d.png"
done
```

### Dataset Size Guidelines

| LoRA Type | Minimum Clips | Recommended |
|-----------|---------------|-------------|
| Motion | 15 | 25-40 |
| Character | 10 | 20-30 |
| Camera | 20 | 30-50 |
| Style | 20 | 40-60 |

---

## Captioning for Video

### Caption Structure

Video captions must describe **temporal/motion** elements, not just static appearance.

**Template:**
```
[trigger], [subject], [action/motion], [direction/speed], 
[duration indicator], [camera angle], [setting]
```

### Motion LoRA Captions

Focus on the movement itself:

```
motion_walk, person walking forward with confident stride, 
arms swinging naturally, moderate pace, continuous motion, 
side view, outdoor sidewalk

motion_walk, man walking toward camera, casual gait, 
slight bounce in step, steady pace, frontal view, 
indoor hallway

motion_walk, woman walking away from camera, elegant posture,
smooth heel-to-toe motion, slow pace, rear three-quarter view,
studio backdrop
```

**Include:**
- Motion trigger word
- Subject (generic, not specific person)
- Detailed motion description
- Speed/pace
- Direction of movement
- Camera angle

### Character Video LoRA Captions

Focus on the person AND their motion:

```
sks_person, woman with brown hair speaking to camera,
natural head movements and gestures, animated expression,
medium shot, indoor office setting

sks_person, woman with brown hair walking through park,
casual stride, looking around, gentle wind in hair,
tracking shot, afternoon lighting

sks_person, woman with brown hair sitting at desk,
typing on keyboard, occasional glances at camera,
slight head tilts, static medium shot, home office
```

**Include:**
- Character trigger
- Character description
- Current action/motion
- Facial expressions/reactions
- Camera setup
- Environment

### Camera Motion LoRA Captions

Focus on camera movement:

```
camera_pan_right, smooth horizontal pan from left to right,
revealing mountain landscape, steady speed, 3 second duration,
wide establishing shot

camera_dolly_in, slow forward dolly movement toward subject,
face coming into focus, dramatic approach, 2 second push,
medium to close-up transition

camera_orbit, 180 degree orbit around standing figure,
counterclockwise motion, consistent distance, product showcase style,
studio lighting, 4 second rotation
```

**Include:**
- Camera motion trigger
- Direction of movement
- Speed/duration
- Subject relationship
- Shot type transition
- Purpose/style

### Style LoRA Captions (Video)

Focus on visual style elements:

```
style_anime, animated character running, cel-shaded rendering,
vibrant colors, clean outlines, dynamic action lines,
exaggerated motion blur, side scrolling view

style_anime, two characters conversing, expressive faces,
large eyes with highlights, soft background, 
limited animation style, medium two-shot

style_noir, detective walking down alley, high contrast 
black and white, dramatic shadows, film grain texture,
rain effects, low angle tracking shot
```

---

## Training Configuration

### Base Configuration (A100 80GB)

```yaml
[model_arguments]
pretrained_model_name_or_path = "Wan-AI/Wan2.2-T2V-14B"

[dataset_arguments]
train_data_dir = "./dataset"
output_dir = "./output"
output_name = "wan22_lora"
video_length = 16
video_sample_stride = 4
resolution = [512, 512]

[network_arguments]
network_dim = 32
network_alpha = 16
network_train_unet_only = true

[training_arguments]
max_train_steps = 800
train_batch_size = 1
gradient_accumulation_steps = 4
gradient_checkpointing = true
mixed_precision = "bf16"
```

### Configuration by LoRA Type

**Motion LoRA:**
```yaml
network_dim = 32
max_train_steps = 600-1000
# Focus on temporal attention layers
```

**Character LoRA:**
```yaml
network_dim = 48
max_train_steps = 800-1200
# Include spatial attention for appearance
```

**Camera LoRA:**
```yaml
network_dim = 24
max_train_steps = 500-800
# Camera motion is simpler pattern
```

**Style LoRA:**
```yaml
network_dim = 32
max_train_steps = 600-1000
network_dropout = 0.15  # Higher for style transfer
```

---

## Cloud Training (Vast.ai)

### Recommended Instance

Search for:
- **GPU:** A100 80GB (preferred) or H100
- **Image:** `pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel`
- **Storage:** 100GB minimum
- **Cost:** ~$2-4/hour

### Setup Script

```bash
#!/bin/bash
# WAN 2.2 training setup for Vast.ai

# Install dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate safetensors
pip install decord  # For video loading

# Clone training repo
git clone https://github.com/kohya-ss/sd-scripts.git
cd sd-scripts
pip install -r requirements.txt

# Download WAN 2.2 model (requires access)
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Wan-AI/Wan2.2-T2V-14B', local_dir='./models/wan22')
"
```

### Training Command

```bash
python wan_train_network.py \
    --config /workspace/configs/wan22_video_lora.yaml \
    --pretrained_model_name_or_path ./models/wan22 \
    --train_data_dir /workspace/dataset \
    --output_dir /workspace/output
```

---

## Testing & Inference

### Quick Test

After training, test your LoRA:

```python
from diffusers import WanPipeline
import torch

pipe = WanPipeline.from_pretrained(
    "Wan-AI/Wan2.2-T2V-14B",
    torch_dtype=torch.float16
)
pipe.load_lora_weights("./output/wan22_lora.safetensors")
pipe.to("cuda")

# Generate test video
video = pipe(
    prompt="motion_walk, person walking forward, side view",
    num_frames=16,
    guidance_scale=7.5,
).frames

# Save video
export_to_video(video, "test_output.mp4", fps=8)
```

### Inference Parameters

| Parameter | Motion | Character | Camera | Style |
|-----------|--------|-----------|--------|-------|
| LoRA strength | 0.7-1.0 | 0.8-1.0 | 0.6-0.9 | 0.5-0.8 |
| Guidance | 7-9 | 7-8 | 6-8 | 6-8 |
| Steps | 30-50 | 30-50 | 25-40 | 30-50 |

---

## Troubleshooting

### Out of Memory (OOM)

**Solutions:**
1. Reduce `video_length` (16 → 8 frames)
2. Reduce `resolution` (512 → 384)
3. Reduce `network_dim` (32 → 16)
4. Ensure `gradient_checkpointing = true`
5. Use `train_batch_size = 1`

### Motion Not Learning

**Possible causes:**
- Captions don't describe motion
- Too few training clips
- Motion inconsistent across clips

**Solutions:**
- Rewrite captions to emphasize motion
- Add more training data
- Ensure clips show same motion type

### Character Inconsistent Across Frames

**Possible causes:**
- Rank too low
- Not enough character-focused clips
- Mixed with too much motion variation

**Solutions:**
- Increase rank to 48-64
- Add more close-up/portrait videos
- Use consistent clothing in dataset

### Temporal Flickering

**Possible causes:**
- Training instability
- Learning rate too high
- Insufficient temporal attention training

**Solutions:**
- Lower learning rate
- Add `min_snr_gamma = 5.0`
- Increase training steps
- Ensure `enable_temporal_attention_training = true`

### Style Not Transferring

**Possible causes:**
- Style too subtle
- Dataset style inconsistent
- Overfitting to content

**Solutions:**
- Use more obviously stylized content
- Increase `network_dropout`
- Add more diverse content with same style
