# LoRA Merging & Optimization Guide

This guide provides detailed explanations of LoRA merging techniques, when to use them, and how they work internally.

## Table of Contents

- [Understanding LoRA Structure](#understanding-lora-structure)
- [Merging Methods](#merging-methods)
- [Optimization Techniques](#optimization-techniques)
- [Practical Examples](#practical-examples)
- [Troubleshooting](#troubleshooting)

---

## Understanding LoRA Structure

### What is a LoRA?

LoRA (Low-Rank Adaptation) stores weight modifications as two small matrices instead of modifying the full model weights.

```
Original weight: W (large matrix, e.g., 4096 × 4096)
LoRA modification: ΔW = B × A
  - A (down projection): rank × input_dim (e.g., 64 × 4096)
  - B (up projection): output_dim × rank (e.g., 4096 × 64)
```

**During inference:**
```
Output = Input × (W + ΔW)
       = Input × (W + B × A)
```

### Key LoRA Parameters

| Parameter | Description | Typical Values |
|-----------|-------------|----------------|
| **Rank** | Dimensions of A and B matrices | 8-128 |
| **Alpha** | Scaling factor for LoRA weights | Usually rank or rank/2 |
| **Layers** | Which model layers have LoRA | Varies by model |

### File Structure

A LoRA safetensors file contains:
```
{
  "lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight": tensor,
  "lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight": tensor,
  "lora_unet_down_blocks_0_attentions_0_proj_in.alpha": tensor,
  ...
}
```

---

## Merging Methods

### Method 1: Simple Addition (Weighted Sum)

The simplest and fastest merging approach.

#### How It Works

1. Load each LoRA's weight tensors
2. Multiply each tensor by its weight ratio
3. Sum the weighted tensors element-wise
4. Save the result

**Mathematical Formula:**
```
merged_weight = (weight_A × lora_A) + (weight_B × lora_B) + ...
```

**Example:**
```
LoRA A (face): weight = 0.7
LoRA B (style): weight = 0.3

For each layer:
  merged.down = (0.7 × A.down) + (0.3 × B.down)
  merged.up = (0.7 × A.up) + (0.3 × B.up)
```

#### When to Use

✅ **Good for:**
- Combining complementary LoRAs (face + style)
- Quick iterations and testing
- LoRAs trained on same base model

❌ **Not ideal for:**
- Many LoRAs (>3) with conflicting concepts
- LoRAs with different ranks
- When precise control is needed

#### Usage

```bash
python lora_merger.py \
    --method add \
    --loras face_lora.safetensors:0.7 style_lora.safetensors:0.3 \
    --output merged.safetensors
```

---

### Method 2: SVD Merge (Singular Value Decomposition)

Re-decomposes merged weights for cleaner results and optional rank adjustment.

#### How It Works

**Step 1: Weighted Merge**
First, merge LoRAs using weighted addition (same as above).

**Step 2: Reconstruct Full Delta**
For each LoRA layer, reconstruct the full weight delta:
```
delta_W = up × down    # (out_dim × in_dim)
```

**Step 3: Apply SVD**
Decompose the delta matrix using Singular Value Decomposition:
```
U, S, Vh = SVD(delta_W)

Where:
- U: Left singular vectors (out_dim × rank)
- S: Singular values (rank diagonal)
- Vh: Right singular vectors (rank × in_dim)
```

**Step 4: Truncate**
Keep only the top-k singular values (where k = target_rank):
```
U_truncated = U[:, :k]
S_truncated = S[:k]
Vh_truncated = Vh[:k, :]
```

**Step 5: Create New LoRA Factors**
Reconstruct smaller LoRA matrices:
```
new_down = sqrt(S_truncated) × Vh_truncated    # (k × in_dim)
new_up = U_truncated × sqrt(S_truncated)       # (out_dim × k)
```

#### Why SVD Works

SVD finds the most important "directions" in the weight changes. The singular values tell you how much each direction contributes. By keeping only the largest singular values, you preserve the most important features while discarding noise.

```
Energy retained ≈ sum(S_kept) / sum(S_all)
```

Typically, keeping 50-75% of the rank retains >95% of the energy.

#### When to Use

✅ **Good for:**
- Reducing merged LoRA size
- Cleaning up noisy merges
- Combining many LoRAs into one
- Standardizing rank across merged LoRAs

❌ **Not ideal for:**
- When you need exact weight preservation
- Very small target ranks (may lose detail)

#### Usage

```bash
# Merge and reduce to rank 32
python lora_merger.py \
    --method svd \
    --loras lora_a.safetensors:0.6 lora_b.safetensors:0.4 \
    --output merged_svd.safetensors \
    --new-rank 32
```

---

### Method 3: TIES Merge (Task Interference Elimination)

Advanced method that intelligently resolves conflicts between LoRAs.

#### The Problem with Simple Merging

When LoRAs are trained on different tasks, they may make conflicting weight changes:
- LoRA A increases a weight by +0.5
- LoRA B decreases the same weight by -0.3
- Simple average: +0.1 (neither task is well-served)

TIES addresses this by identifying and resolving these conflicts.

#### How It Works

**Step 1: Load All LoRAs**
Stack all LoRA weight tensors:
```
stacked = [lora_1_weights, lora_2_weights, lora_3_weights, ...]
```

**Step 2: TRIM - Remove Small Magnitudes**
Zero out weights below a threshold (controlled by `density`):
```
threshold = quantile(|stacked|, 1 - density)
stacked[|stacked| < threshold] = 0
```

This removes noise and focuses on significant changes.

**Step 3: ELECT - Sign Voting**
For each weight position, count how many LoRAs want it positive vs negative:
```
signs = sign(stacked)  # +1, -1, or 0
sign_sum = sum(signs, axis=loras)
elected_sign = sign(sign_sum)
```

Then, zero out weights with the "losing" sign:
```
for each lora:
    if sign(weight) != elected_sign:
        weight = 0
```

**Step 4: MERGE - Average Aligned Weights**
Average the remaining weights (those that "agreed"):
```
non_zero_count = count(stacked != 0)
merged = sum(stacked) / non_zero_count
```

#### Visual Example

```
Position [i,j] across 3 LoRAs:
  LoRA 1: +0.5
  LoRA 2: -0.3
  LoRA 3: +0.2

Step 2 (TRIM with density=0.7):
  Threshold might be 0.25
  LoRA 3's +0.2 gets zeroed: 0

Step 3 (ELECT):
  Signs: +1, -1, 0
  Sum: 0 → tie, defaults to +1
  LoRA 2's -0.3 gets zeroed (wrong sign)

Step 4 (MERGE):
  Average of remaining: +0.5 / 1 = +0.5

Result: +0.5 (preserves LoRA 1's stronger signal)
```

#### When to Use

✅ **Good for:**
- Merging 3+ diverse LoRAs
- Combining LoRAs with different training goals
- Preserving distinct capabilities from each LoRA
- Reducing interference between conflicting updates

❌ **Not ideal for:**
- Just 2 LoRAs (simpler methods work fine)
- LoRAs that should average (not compete)
- When you want all changes preserved

#### Usage

```bash
python lora_merger.py \
    --method ties \
    --loras face.safetensors style.safetensors pose.safetensors \
    --output merged_ties.safetensors \
    --density 0.7
```

---

## Optimization Techniques

### Rank Reduction

Reduce LoRA size while preserving quality.

#### How It Works

Uses SVD to find the most important weight directions and discards the rest.

```bash
python lora_optimizer.py \
    --reduce-rank lora.safetensors \
    --output smaller_lora.safetensors \
    --target-rank 32
```

#### Rank Selection Guidelines

| Original Rank | Target Rank | Expected Quality |
|---------------|-------------|------------------|
| 128 | 64 | ~99% |
| 128 | 32 | ~95% |
| 64 | 32 | ~98% |
| 64 | 16 | ~90% |

### Weight Pruning

Remove small-magnitude weights.

#### How It Works

1. Identify weights below a magnitude threshold
2. Set them to zero
3. Result is sparser but functionally similar

```bash
python lora_optimizer.py \
    --prune lora.safetensors \
    --output pruned_lora.safetensors \
    --prune-ratio 0.2
```

#### Benefits

- Can improve generalization
- Reduces noise from training
- May slightly reduce file size (with compression)

### Quantization

Convert to lower precision formats.

```bash
python lora_optimizer.py \
    --quantize lora.safetensors \
    --output quantized_lora.safetensors \
    --dtype fp16
```

---

## Practical Examples

### Example 1: Face + Style Merge

Combine a face LoRA with a style LoRA:

```bash
# Use higher weight for face (identity is critical)
python lora_merger.py \
    --method add \
    --loras my_face.safetensors:0.8 anime_style.safetensors:0.3 \
    --output face_anime.safetensors
```

Note: Weights can sum >1.0 for stronger effects.

### Example 2: Multi-Concept Merge

Combine face + clothing + pose:

```bash
# Use TIES for multiple concepts
python lora_merger.py \
    --method ties \
    --loras face.safetensors:1.0 hat.safetensors:1.0 sitting.safetensors:1.0 \
    --output multi_concept.safetensors \
    --density 0.7
```

### Example 3: Merge and Compress

Merge multiple LoRAs and reduce size:

```bash
# First merge
python lora_merger.py \
    --method svd \
    --loras lora1.safetensors lora2.safetensors lora3.safetensors \
    --output merged.safetensors \
    --new-rank 48

# Then prune
python lora_optimizer.py \
    --prune merged.safetensors \
    --output final.safetensors \
    --prune-ratio 0.15
```

---

## Troubleshooting

### Merged LoRA Doesn't Activate

**Possible causes:**
- Weights too low (try increasing ratios)
- Conflicting concepts canceling out
- Trigger words not in prompt

**Solutions:**
- Use TIES merge instead of simple add
- Test each LoRA individually first
- Try higher merge weights

### Quality Degradation After Merge

**Possible causes:**
- Rank reduction too aggressive
- Conflicting weight directions
- Incompatible LoRAs

**Solutions:**
- Use higher target rank
- Try SVD merge for cleaner results
- Verify LoRAs work well individually

### File Size Larger Than Expected

**Possible causes:**
- Merging increases effective rank
- No compression applied

**Solutions:**
- Use SVD merge with reduced rank
- Apply weight pruning
- Ensure fp16 quantization

### Merged LoRA Has Artifacts

**Possible causes:**
- LoRAs trained at different strengths
- Noise accumulation from multiple merges

**Solutions:**
- Normalize LoRA strengths before merging
- Use TIES with higher density
- Apply light pruning to remove noise
