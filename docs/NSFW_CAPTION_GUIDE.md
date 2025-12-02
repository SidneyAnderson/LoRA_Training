# NSFW Caption Guide for LoRA Training

Complete guide for captioning explicit content for FLUX, Pony SDXL, and WAN 2.2 video models.

## Table of Contents

- [Overview](#overview)
- [Captioning Tools](#captioning-tools)
- [FLUX NSFW Captions](#flux-nsfw-captions)
- [Pony SDXL NSFW Captions](#pony-sdxl-nsfw-captions)
- [WAN 2.2 NSFW Video Captions](#wan-22-nsfw-video-captions)
- [Tag Reference](#tag-reference)
- [Best Practices](#best-practices)

---

## Overview

### Why NSFW Captions Differ

NSFW content requires specific captioning approaches:

1. **Anatomical accuracy** - Body parts need explicit description
2. **Action specificity** - Sexual acts require clear terminology
3. **Rating classification** - Models may need rating tags
4. **Consent context** - Professional adult content terminology

### Model-Specific Requirements

| Model | Caption Style | NSFW Handling |
|-------|--------------|---------------|
| FLUX | Natural language | Explicit descriptions work |
| Pony SDXL | Booru tags | Rating tags + explicit tags |
| WAN 2.2 | Natural + motion | Motion-focused explicit descriptions |

---

## Captioning Tools

### Available Tools

| Tool | Best For | Output Style |
|------|----------|--------------|
| `nsfw_caption_generator.py` | All NSFW content | Multiple formats |
| WD Tagger | Pony/SDXL anime | Booru tags |
| JoyTag | Realistic content | General tags |
| Template | Consistent formatting | Structured |
| Manual Review | Quality control | Custom |

### Quick Start

```bash
# Pony SDXL - Use WD Tagger
python scripts/nsfw_caption_generator.py \
    --input ./dataset \
    --method wd_tagger \
    --trigger sks_character \
    --include-rating

# FLUX - Use template
python scripts/nsfw_caption_generator.py \
    --input ./dataset \
    --method template \
    --template flux_explicit \
    --trigger sks_person \
    --interactive

# Review and edit
python scripts/nsfw_caption_generator.py \
    --input ./dataset \
    --method review \
    --trigger sks_person \
    --format flux
```

---

## FLUX NSFW Captions

### Format

FLUX uses natural language descriptions. Be explicit and detailed.

**Structure:**
```
[trigger], [subject + appearance], [body description], [clothing/nudity state],
[pose/position], [action if any], [expression], [setting], [lighting], [camera angle]
```

### Body Description Terms

**Breasts:**
- small breasts, medium breasts, large breasts
- perky, natural, firm

**Build:**
- slim, athletic, curvy, voluptuous, petite, muscular

**Skin:**
- pale skin, tan, dark skin, freckled
- smooth skin, oiled skin, wet skin

**Other:**
- shaved, trimmed, natural (pubic hair)
- pierced nipples, tattoos

### State/Clothing Terms

- nude, naked, fully nude
- topless, bottomless, partially undressed
- in lingerie, in underwear, in bikini
- wearing [specific item] only

### Pose Terms

- lying on back, lying on side, lying face down
- standing, leaning against wall
- sitting, sitting with legs spread
- kneeling, on all fours, bent over
- spread legs, legs apart, legs raised

### Expression Terms

- seductive expression, bedroom eyes
- aroused, pleasure, orgasmic
- playful, teasing, inviting
- eyes closed, mouth open

### Example Captions

**Character LoRA - Explicit:**
```
sks_person, nude woman with long brown hair and green eyes, 
medium natural breasts, slim athletic figure, smooth pale skin,
lying on bed with legs slightly parted, hands above head,
seductive expression looking at camera, bedroom with white sheets,
soft warm lighting from window, eye-level intimate shot
```

**Character LoRA - Suggestive:**
```
sks_person, woman with brown hair in black lingerie, 
lace bra and matching panties, sitting on edge of bed,
leaning back on hands, playful teasing expression,
modern bedroom, soft ambient lighting, three-quarter view
```

**Character LoRA - Action:**
```
sks_person, nude woman with brown hair, touching herself,
hand between legs, eyes closed in pleasure, lying on white sheets,
bedroom setting, natural daylight, intimate close framing
```

---

## Pony SDXL NSFW Captions

### Format

Pony uses booru-style comma-separated tags with specific ordering.

**Structure:**
```
[quality], [rating], [source], [trigger], [subject], [body tags], 
[clothing/state], [pose], [action], [expression], [setting]
```

### Required Tags

**Quality (always include):**
```
score_9, score_8_up, score_7_up
```

**Rating (choose one):**
```
rating_safe
rating_questionable
rating_explicit
```

**Source:**
```
source_anime, source_cartoon, source_pony, source_furry
```

### Body Tags

**Breasts:**
```
flat_chest, small_breasts, medium_breasts, large_breasts, huge_breasts
```

**Nipples:**
```
nipples, erect_nipples, puffy_nipples, inverted_nipples
```

**Genitals:**
```
pussy, vagina, spread_pussy, wet_pussy
penis, erection, balls
anus, ass, spread_ass
```

**Body:**
```
slim, athletic, curvy, muscular, chubby
wide_hips, narrow_waist, thick_thighs
```

### State Tags

```
nude, naked, completely_nude
topless, bottomless
underwear, lingerie, bikini
clothed, partially_clothed
undressing, clothes_removed
```

### Pose Tags

```
standing, sitting, lying, kneeling
on_back, on_side, on_stomach
all_fours, bent_over, spread_legs
legs_up, legs_apart
presenting, presenting_pussy, presenting_ass
```

### Action Tags

```
masturbation, fingering
touching_self, groping
sex, penetration, vaginal, anal
oral, blowjob, cunnilingus
handjob, footjob
```

### Expression Tags

```
blush, heavy_blush
smile, open_mouth
aroused, ahegao
orgasm, cum_on_face, cum_in_mouth
```

### Example Captions

**Explicit Solo:**
```
score_9, score_8_up, rating_explicit, source_anime, sks_character,
1girl, solo, nude, medium_breasts, nipples, pussy, 
brown_hair, green_eyes, lying, on_back, spread_legs,
masturbation, fingering, blush, aroused, 
bedroom, on_bed, looking_at_viewer
```

**Suggestive:**
```
score_9, score_8_up, rating_questionable, source_anime, sks_character,
1girl, solo, lingerie, black_bra, black_panties, cleavage,
brown_hair, green_eyes, sitting, on_bed, seductive_smile,
bedroom, dim_lighting
```

**Safe Reference:**
```
score_9, score_8_up, rating_safe, source_anime, sks_character,
1girl, solo, school_uniform, brown_hair, green_eyes,
standing, looking_at_viewer, smile, classroom
```

---

## WAN 2.2 NSFW Video Captions

### Format

Video captions must describe motion and temporal elements.

**Structure:**
```
[trigger], [subject], [action/motion], [motion details], [body state],
[body movement description], [expression changes], [setting], [camera motion]
```

### Motion Description Terms

**Movement speed:**
- slowly, gradually, quickly
- gentle, aggressive, rhythmic
- continuous, intermittent

**Motion type:**
- undressing, removing clothing
- caressing, touching, stroking
- thrusting, grinding, bouncing
- walking sensually, swaying hips

### Example Captions

**Motion LoRA - Undressing:**
```
nsfw_motion, woman slowly removing shirt, pulling fabric up and over head,
revealing bare torso gradually, smooth unhurried movement,
seductive eye contact with camera, bedroom setting,
static medium shot capturing full motion
```

**Motion LoRA - Sensual Movement:**
```
nsfw_motion, nude woman swaying hips side to side, 
hands running through hair, slow sensual dance movement,
body undulating rhythmically, eyes half-closed,
dimly lit room, tracking shot following movement
```

**Character Video LoRA:**
```
sks_person, woman with long brown hair, topless in bed,
shifting position from lying to sitting, natural body movement,
breasts moving naturally with motion, relaxed expression becoming playful,
bright bedroom, morning light, medium shot static camera
```

**Character Video LoRA - Explicit:**
```
sks_person, nude woman with brown hair, masturbating on bed,
hand moving rhythmically between legs, body tensing and relaxing,
expression shifting from relaxed to aroused, eyes closing periodically,
intimate bedroom setting, soft lighting, close medium shot
```

---

## Tag Reference

### Quick Reference - Body Parts

| English | Pony Tag | FLUX Description |
|---------|----------|------------------|
| Small chest | flat_chest, small_breasts | small breasts, petite chest |
| Medium chest | medium_breasts | medium breasts, average bust |
| Large chest | large_breasts, huge_breasts | large breasts, big bust |
| Nipples visible | nipples, erect_nipples | visible nipples, erect nipples |
| Vagina | pussy, vagina | vagina, between legs |
| Buttocks | ass, butt | buttocks, rear, behind |
| Full nude | nude, naked | completely nude, fully naked |

### Quick Reference - Poses

| Pose | Pony Tag | FLUX Description |
|------|----------|------------------|
| On back | on_back, lying | lying on back |
| Legs open | spread_legs, legs_apart | with legs spread apart |
| Doggy style | all_fours, ass_up | on all fours, presenting |
| Kneeling | kneeling, on_knees | kneeling on floor/bed |

### Quick Reference - Actions

| Action | Pony Tag | FLUX Description |
|--------|----------|------------------|
| Touching self | masturbation, fingering | touching herself, masturbating |
| Oral | blowjob, fellatio | performing oral, mouth on |
| Sex | sex, vaginal, penetration | having sex, being penetrated |

---

## Best Practices

### Do's

✅ **Be anatomically specific**
- Name body parts directly
- Describe positions clearly
- Include relevant physical details

✅ **Match your model's style**
- FLUX: Natural sentences
- Pony: Booru tags with underscores
- WAN: Motion-focused descriptions

✅ **Vary your captions**
- Different poses across dataset
- Mix explicit and suggestive
- Include some clothed reference shots

✅ **Describe what's visible**
- Only tag what's actually in the image
- Be accurate about positions
- Match expression to image

### Don'ts

❌ **Don't use vague terms**
- Bad: "sexy pose"
- Good: "lying on back with legs spread"

❌ **Don't copy-paste identical captions**
- Each image needs unique description
- Vary at least pose/expression/angle

❌ **Don't mix styles**
- Keep Pony captions as tags
- Keep FLUX captions as sentences

❌ **Don't forget trigger words**
- Every caption needs trigger
- Same format every time

### Dataset Composition

**Recommended mix for character LoRA:**
```
40% - Explicit content (main training goal)
30% - Suggestive/partial nudity (variety)
20% - Clothed reference (face/identity anchoring)  
10% - Different angles/lighting (generalization)
```

This mix helps the LoRA:
- Learn explicit content generation
- Generalize to different contexts
- Maintain identity in all scenarios

### Quality Control Checklist

Before training, verify:

- [ ] All captions have trigger word
- [ ] Captions accurately describe images
- [ ] Mix of explicit/suggestive/clothed content
- [ ] Various poses represented
- [ ] No duplicate/copy-pasted captions
- [ ] Rating tags correct (Pony)
- [ ] Quality tags included (Pony)
