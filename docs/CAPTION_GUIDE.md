# Caption Generation Guide for LoRA Training

Effective captions are critical for successful LoRA training. This guide covers captioning strategies for different LoRA types and models.

## Table of Contents

- [Overview](#overview)
- [Caption Formats by Model](#caption-formats-by-model)
- [Captioning by LoRA Type](#captioning-by-lora-type)
- [Automated Captioning Tools](#automated-captioning-tools)
- [Manual Captioning Best Practices](#manual-captioning-best-practices)
- [Common Mistakes](#common-mistakes)

---

## Overview

### Why Captions Matter

Captions teach the model what concepts to associate with your training images. Poor captions lead to:
- LoRAs that don't activate reliably
- Unwanted concept bleeding
- Overfitting to irrelevant details
- Poor generalization

### The Golden Rules

1. **Be consistent** - Use the same trigger word format across all captions
2. **Be specific** - Describe what's unique about the subject
3. **Be diverse** - Vary the descriptive elements while keeping the trigger consistent
4. **Be accurate** - Only describe what's actually in the image

---

## Caption Formats by Model

### FLUX (Natural Language)

FLUX works best with natural language descriptions that read like sentences.

**Format:**
```
[trigger], [description of subject], [pose/action], [clothing/appearance], 
[environment/background], [lighting], [technical details]
```

**Good Example:**
```
sks_person, a portrait photo of a woman with brown hair and green eyes, 
looking directly at camera with a slight smile, wearing a blue blazer, 
professional studio setting with neutral gray background, soft diffused lighting
```

**Bad Example:**
```
sks_person, woman, brown hair, green eyes, smile, blue, studio
```

### SDXL (Tag-Based)

SDXL models (including Pony) work better with comma-separated tags.

**Format:**
```
[trigger], [subject tags], [appearance tags], [pose tags], [setting tags], [quality tags]
```

**Good Example:**
```
sks_person, 1woman, portrait, brown_hair, green_eyes, slight_smile, 
blue_blazer, looking_at_viewer, gray_background, studio_lighting, 
photorealistic, high_resolution, detailed
```

### Pony SDXL (Booru Tags)

Pony uses booru-style tags with quality ratings.

**Format:**
```
[quality scores], [source], [trigger], [subject], [appearance], [pose], [setting]
```

**Good Example:**
```
score_9, score_8_up, source_anime, sks_character, 1girl, brown_hair, 
green_eyes, school_uniform, standing, looking_at_viewer, classroom, 
detailed_background, masterpiece
```

### WAN 2.2 (Video - Motion Descriptions)

WAN 2.2 video captions must describe **temporal and motion** elements.

**Format:**
```
[trigger], [subject], [action/motion], [direction/speed], 
[duration indicator], [camera angle], [setting]
```

**Good Example (Motion):**
```
motion_walk, person walking forward with natural gait, arms swinging 
rhythmically, moderate steady pace, continuous motion, side profile view, 
outdoor urban sidewalk
```

**Good Example (Character Video):**
```
sks_person, woman with brown hair speaking animatedly, natural head 
movements and hand gestures, expressive facial changes, medium shot, 
indoor office setting with soft lighting
```

**Good Example (Camera Motion):**
```
camera_pan_right, smooth horizontal pan revealing mountain landscape, 
steady consistent speed, 3 second duration, wide establishing shot, 
golden hour lighting
```

---

## Captioning by LoRA Type

### Face/Identity LoRA

**Goal:** Capture the unique features that define this person.

**Include:**
- Face shape, distinctive features
- Hair color, style, length
- Eye color, shape
- Skin tone
- Age range
- Expression

**Caption Template (FLUX):**
```
sks_person, [shot type] photo of a [age] [gender] with [hair], 
[eye color] eyes, [distinctive features], [expression], 
[clothing if visible], [setting], [lighting]
```

**Examples:**
```
sks_person, portrait photo of a middle-aged man with short gray hair, 
blue eyes, prominent cheekbones and a strong jawline, neutral expression, 
wearing a dark suit, office background, natural window light

sks_person, candid photo of a young woman with long curly black hair, 
brown eyes and freckles, laughing, casual summer dress, 
outdoor park setting, golden hour lighting
```

### Anime Style LoRA

**Goal:** Capture the visual style elements consistently.

**Include:**
- Line work style (clean, sketchy, bold)
- Color palette characteristics
- Shading technique
- Eye style
- General aesthetic

**Caption Template:**
```
animestyle, [style descriptors], [subject], [colors/aesthetic], 
[quality indicators]
```

**Examples:**
```
animestyle, clean linework, vibrant colors, cell shading, 1girl, 
portrait, colorful background, professional quality illustration

animestyle, soft pastel colors, gentle shading, watercolor aesthetic, 
landscape, fantasy forest, dreamy atmosphere, artistic
```

### Product Placement LoRA

**Goal:** Teach the model to recognize and recreate a specific product.

**Include:**
- Product name/trigger
- Product type/category
- Distinctive visual features
- Materials, colors
- Context/usage

**Caption Template:**
```
sks_product, [product description], [distinctive features], 
[angle/view], [context], [lighting style]
```

**Examples:**
```
sks_product, wireless over-ear headphones with rose gold accents, 
cushioned earpads with memory foam, premium matte finish, 
three-quarter view, white background, product photography lighting

sks_product, wireless over-ear headphones, person wearing the headphones, 
listening to music, urban coffee shop setting, lifestyle photography
```

### Clothing/Accessory LoRA (Hats, Outfits)

**Goal:** Teach the item, not the wearer. Vary the wearer extensively.

**Include:**
- Item trigger + description
- Distinctive features of the item
- Material, color, style
- Different wearers (critical!)
- Different contexts

**Caption Template:**
```
[person description] wearing sks_item, [item description], 
[distinctive features], [setting], [lighting]
```

**Examples (Hat LoRA):**
```
young man with short blonde hair wearing sks_item, vintage brown fedora 
with black band, felt material with slight weathering, outdoor street 
photography, natural daylight

older woman with gray hair wearing sks_item, vintage brown fedora 
with black band, elegant pose, indoor portrait studio, soft lighting

sks_item product shot, vintage brown fedora with black band and 
decorative feather, displayed on wooden hat stand, white background, 
commercial photography
```

### Action Pose LoRA

**Goal:** Teach a specific pose/action that can apply to any subject.

**Include:**
- Action trigger word
- Specific phase of the action
- Body positioning
- Different subjects performing the action
- Clear motion indication

**Caption Template:**
```
[subject] actionpose_[action], [specific pose description], 
[body details], [setting], [camera angle]
```

**Examples (Jumping):**
```
athletic man actionpose_jumping, mid-air with legs tucked, arms spread 
for balance, peak of jump, beach setting, side profile view

young girl actionpose_jumping, joyful leap with arms raised high, 
dress flowing upward, grassy field, front view, golden hour

dancer actionpose_jumping, ballet grand jeté, extended legs in split, 
graceful arm position, stage setting, dramatic side lighting
```

**Examples (Running):**
```
marathon runner actionpose_running, mid-stride sprint, powerful form, 
left foot striking ground, city street, side view, sports photography

casual jogger actionpose_running, relaxed pace, earbuds in, 
comfortable stride, park path, three-quarter view, morning light
```

**Examples (Sitting):**
```
businessman actionpose_sitting, relaxed in office chair, legs crossed, 
leaning back slightly, modern office, environmental portrait

woman actionpose_sitting, cross-legged on floor, meditation pose, 
hands on knees, minimalist room, front view, peaceful lighting
```

### Video Motion LoRA (WAN 2.2)

**Goal:** Teach a specific motion pattern for video generation.

**Include:**
- Motion trigger word
- Generic subject (not specific person)
- Detailed motion description
- Direction and speed
- Duration indicators
- Camera angle

**Caption Template:**
```
motion_[action], [subject] [action description], [motion details],
[speed/pace], [direction], [camera angle], [setting]
```

**Examples:**
```
motion_walk, person walking forward with confident stride, arms swinging
naturally in opposition to legs, moderate pace, continuous forward motion,
side profile view, outdoor sidewalk setting

motion_wave, person waving hand in greeting, arm raised with open palm,
gentle side-to-side motion, friendly gesture, frontal view, 
neutral background

motion_dance, dancer performing pirouette, spinning on one foot,
arms in fifth position, graceful rotation, three-quarter view,
dance studio with mirrors
```

### Video Character LoRA (WAN 2.2)

**Goal:** Maintain character appearance consistency across video frames.

**Include:**
- Character trigger
- Physical description
- Current motion/action
- Expressions and reactions
- Camera setup
- Environment

**Caption Template:**
```
sks_person, [physical description], [current action],
[motion details], [expression], [camera shot], [setting]
```

**Examples:**
```
sks_person, woman with long brown hair and green eyes, speaking to camera,
natural head tilts and hand gestures, animated expression with occasional
smiles, medium close-up shot, modern office background

sks_person, woman with long brown hair, walking through city street,
casual confident gait, looking around at surroundings, tracking shot
following from side, urban downtown setting, afternoon light

sks_person, woman with long brown hair, sitting at cafe table,
sipping coffee and reading, subtle movements, relaxed expression,
static medium shot, cozy cafe interior
```

### Camera Motion LoRA (WAN 2.2)

**Goal:** Train specific camera movements that can be applied to any scene.

**Include:**
- Camera motion trigger
- Direction of movement
- Speed and smoothness
- Duration indication
- Subject relationship
- Shot transition type

**Caption Template:**
```
camera_[motion], [movement description], [direction], [speed],
[duration], [shot type], [subject if relevant]
```

**Examples:**
```
camera_pan_left, smooth horizontal pan from right to left, revealing
cityscape panorama, steady consistent speed, 4 second duration,
wide establishing shot, no subject focus

camera_dolly_in, slow forward push toward subject's face, gradual
approach, dramatic tension build, 3 second duration, medium to 
close-up transition, centered framing

camera_orbit, 180 degree counterclockwise rotation around product,
consistent distance maintained, showcase style motion, 5 second
full rotation, product photography setup, white background
```

---

## Automated Captioning Tools

### BLIP-2 (General Purpose)

Best for: Face LoRAs, general subjects, quick captioning

```bash
python caption_generator.py \
    --input ./dataset \
    --method blip2 \
    --trigger "sks_person"
```

**Pros:** Fast, good general descriptions
**Cons:** May miss specific details, sometimes generic

### Florence-2 (Detailed)

Best for: Complex scenes, detailed subjects, high-quality captions

```bash
python caption_generator.py \
    --input ./dataset \
    --method florence2 \
    --trigger "sks_person" \
    --detail high
```

**Pros:** Very detailed, accurate descriptions
**Cons:** Slower, may over-describe

### WD Tagger (Anime/Tags)

Best for: SDXL, Pony, anime-style content

```bash
python caption_generator.py \
    --input ./dataset \
    --method wd_tagger \
    --trigger "sks_character" \
    --threshold 0.35
```

**Pros:** Perfect for booru-style tags, anime content
**Cons:** Not suitable for photorealistic content

### Recommended Workflow

1. **Run automated captioning** to get a baseline
2. **Review samples** - check 5-10 captions for accuracy
3. **Manual refinement** - use interactive mode to fix issues
4. **Consistency check** - ensure trigger word usage is uniform

```bash
# Step 1: Auto-caption
python caption_generator.py --input ./dataset --method blip2 --trigger sks_person

# Step 2: Review and refine
python caption_generator.py --input ./dataset --method review --interactive
```

---

## Manual Captioning Best Practices

### When to Caption Manually

- Small datasets (<20 images)
- Critical training (production LoRAs)
- Unusual subjects
- When auto-captions are consistently wrong

### Writing Good Captions

1. **Start with the trigger word**
   ```
   sks_person, ...
   ```

2. **Add the most important descriptor**
   ```
   sks_person, portrait photo of a woman, ...
   ```

3. **Layer in specific details**
   ```
   sks_person, portrait photo of a woman with red curly hair and blue eyes, ...
   ```

4. **Include context and technical info**
   ```
   sks_person, portrait photo of a woman with red curly hair and blue eyes, 
   wearing a green sweater, neutral expression, studio lighting, gray background
   ```

### Caption Length Guidelines

| LoRA Type | Recommended Length |
|-----------|-------------------|
| Face | 30-50 words |
| Style | 20-40 words |
| Product | 25-45 words |
| Clothing | 30-50 words |
| Action | 25-40 words |

---

## Common Mistakes

### ❌ Inconsistent Trigger Words
```
sks_person, woman with brown hair...
SKS_PERSON, portrait of...
sks person, photo showing...
```
**Fix:** Use exactly the same trigger every time: `sks_person`

### ❌ Over-Describing Irrelevant Details
```
sks_person, woman in blue dress standing on wooden floor with 
visible grain pattern, afternoon sun casting shadows at 
approximately 45 degrees, potted plant visible in corner...
```
**Fix:** Focus on the subject, not the environment minutiae

### ❌ Under-Describing the Subject
```
sks_person, woman, photo
```
**Fix:** Add specific, identifying details

### ❌ Describing Things Not in the Image
```
sks_person, beautiful woman with perfect skin and flowing hair
(but image shows normal person with short hair)
```
**Fix:** Only describe what's actually visible

### ❌ Same Caption for Different Images
```
image1.txt: sks_person, portrait photo
image2.txt: sks_person, portrait photo
image3.txt: sks_person, portrait photo
```
**Fix:** Describe each image's unique elements

---

## Caption Checklists

### Face LoRA Checklist
- [ ] Trigger word present
- [ ] Shot type (portrait, full body, etc.)
- [ ] Hair described (color, length, style)
- [ ] Eyes described (color)
- [ ] Expression mentioned
- [ ] Setting/background noted
- [ ] Lighting described

### Style LoRA Checklist
- [ ] Style trigger present
- [ ] Art style elements described
- [ ] Color palette mentioned
- [ ] Subject type noted
- [ ] Quality indicators included

### Clothing LoRA Checklist
- [ ] Item trigger present
- [ ] Item description detailed
- [ ] Wearer varies across dataset
- [ ] Item features consistent
- [ ] Context/setting noted

### Action LoRA Checklist
- [ ] Action trigger present
- [ ] Specific pose phase described
- [ ] Subject varies across dataset
- [ ] Camera angle noted
- [ ] Action is clearly identifiable

### Video Motion LoRA Checklist (WAN 2.2)
- [ ] Motion trigger present
- [ ] Motion described in detail
- [ ] Direction of movement specified
- [ ] Speed/pace indicated
- [ ] Camera angle noted
- [ ] Subject varies (teaches motion, not person)
- [ ] Temporal words used (continuous, rhythmic, etc.)

### Video Character LoRA Checklist (WAN 2.2)
- [ ] Character trigger present
- [ ] Physical description included
- [ ] Current action described
- [ ] Motion/movement noted
- [ ] Expression mentioned
- [ ] Camera shot type specified
- [ ] Same character across all clips

### Camera Motion LoRA Checklist (WAN 2.2)
- [ ] Camera motion trigger present
- [ ] Direction clearly specified
- [ ] Speed/smoothness described
- [ ] Duration indicated
- [ ] Shot type/transition noted
- [ ] Various scenes (teaches camera, not content)
