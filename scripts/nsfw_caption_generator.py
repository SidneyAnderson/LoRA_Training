#!/usr/bin/env python3
"""
NSFW Caption Generator for LoRA Training
Supports: WD Tagger, JoyTag, Eva-02 CLIP, Template-based, Manual Review

Models:
- WD Tagger: Booru-style tags including NSFW tags (best for Pony/SDXL)
- JoyTag: Open-source NSFW-aware tagger
- Template: Semi-automated with NSFW templates
- Manual: Interactive editing with suggestions
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import json

# Image extensions
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def get_image_files(directory: Path) -> List[Path]:
    """Get all image files in directory recursively."""
    images = []
    for ext in IMAGE_EXTENSIONS:
        images.extend(directory.rglob(f'*{ext}'))
        images.extend(directory.rglob(f'*{ext.upper()}'))
    return sorted(images)


class WDTaggerNSFW:
    """
    WD Tagger with NSFW tags enabled.
    Best for: Pony SDXL, anime-style content
    Outputs: Booru-style comma-separated tags
    """
    
    def __init__(self, trigger: str = "", threshold: float = 0.35, 
                 include_rating: bool = True):
        self.trigger = trigger
        self.threshold = threshold
        self.include_rating = include_rating
        self.model = None
    
    def load_model(self):
        if self.model is not None:
            return
        
        print("Loading WD Tagger (NSFW enabled)...")
        try:
            from huggingface_hub import hf_hub_download
            import pandas as pd
            import onnxruntime as ort
            
            # Download model
            model_path = hf_hub_download(
                "SmilingWolf/wd-swinv2-tagger-v3", 
                "model.onnx"
            )
            tags_path = hf_hub_download(
                "SmilingWolf/wd-swinv2-tagger-v3", 
                "selected_tags.csv"
            )
            
            self.tags_df = pd.read_csv(tags_path)
            self.tag_names = self.tags_df['name'].tolist()
            self.tag_categories = self.tags_df['category'].tolist()
            
            self.session = ort.InferenceSession(
                model_path, 
                providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
            )
            print("WD Tagger loaded")
            
        except ImportError as e:
            print(f"ERROR: Missing dependencies: {e}")
            print("Install: pip install onnxruntime-gpu pandas huggingface_hub")
            sys.exit(1)
    
    def caption(self, image_path: Path) -> str:
        from PIL import Image
        import numpy as np
        
        self.load_model()
        
        # Preprocess
        image = Image.open(image_path).convert("RGB")
        image = image.resize((448, 448), Image.LANCZOS)
        image_array = np.array(image).astype(np.float32)
        image_array = image_array[:, :, ::-1]  # RGB to BGR
        image_array = np.expand_dims(image_array, 0)
        
        # Inference
        input_name = self.session.get_inputs()[0].name
        output_name = self.session.get_outputs()[0].name
        probs = self.session.run([output_name], {input_name: image_array})[0][0]
        
        # Collect tags by category
        rating_tags = []
        general_tags = []
        character_tags = []
        
        for i, prob in enumerate(probs):
            if prob > self.threshold:
                tag = self.tag_names[i]
                category = self.tag_categories[i]
                
                if category == 9:  # Rating
                    if self.include_rating:
                        rating_tags.append((tag, prob))
                elif category == 0:  # General
                    general_tags.append((tag, prob))
                elif category == 4:  # Character
                    character_tags.append((tag, prob))
        
        # Sort by probability
        rating_tags.sort(key=lambda x: -x[1])
        general_tags.sort(key=lambda x: -x[1])
        
        # Build caption
        parts = []
        
        # Add quality scores for Pony
        parts.append("score_9")
        parts.append("score_8_up")
        
        # Add rating
        if rating_tags:
            rating = rating_tags[0][0]
            if "explicit" in rating or "questionable" in rating:
                parts.append(f"rating_{rating.split('_')[-1] if '_' in rating else rating}")
        
        # Add source
        parts.append("source_anime")
        
        # Add trigger
        if self.trigger:
            parts.append(self.trigger)
        
        # Add general tags (limit to top 25)
        for tag, _ in general_tags[:25]:
            parts.append(tag.replace(' ', '_'))
        
        return ", ".join(parts)


class JoyTagCaptioner:
    """
    JoyTag - Open source NSFW-aware tagger.
    Best for: Realistic content, detailed body tags
    Outputs: Comma-separated tags
    """
    
    def __init__(self, trigger: str = "", threshold: float = 0.4):
        self.trigger = trigger
        self.threshold = threshold
        self.model = None
    
    def load_model(self):
        if self.model is not None:
            return
        
        print("Loading JoyTag model...")
        try:
            import torch
            from PIL import Image
            from huggingface_hub import hf_hub_download
            import json
            
            # JoyTag uses CLIP-based architecture
            model_path = hf_hub_download(
                "fancyfeast/joytag", 
                "model.safetensors"
            )
            config_path = hf_hub_download(
                "fancyfeast/joytag",
                "config.json"
            )
            tags_path = hf_hub_download(
                "fancyfeast/joytag",
                "top_tags.txt"
            )
            
            # Load tags
            with open(tags_path, 'r') as f:
                self.tags = [line.strip() for line in f.readlines()]
            
            # Load model
            from safetensors.torch import load_file
            import timm
            
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Create model (ViT-based)
            self.model = timm.create_model(
                'vit_base_patch16_224',
                pretrained=False,
                num_classes=len(self.tags)
            )
            
            state_dict = load_file(model_path)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()
            
            # Image transform
            self.transform = timm.data.create_transform(
                input_size=(224, 224),
                is_training=False,
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            )
            
            print(f"JoyTag loaded on {self.device}")
            
        except Exception as e:
            print(f"ERROR loading JoyTag: {e}")
            print("JoyTag may require manual setup. Using fallback...")
            self.model = "fallback"
    
    def caption(self, image_path: Path) -> str:
        from PIL import Image
        import torch
        
        self.load_model()
        
        if self.model == "fallback":
            return self._fallback_caption(image_path)
        
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            logits = self.model(image_tensor)
            probs = torch.sigmoid(logits)[0]
        
        # Get tags above threshold
        tags = []
        for i, prob in enumerate(probs):
            if prob.item() > self.threshold:
                tags.append((self.tags[i], prob.item()))
        
        tags.sort(key=lambda x: -x[1])
        
        # Build caption
        parts = []
        if self.trigger:
            parts.append(self.trigger)
        
        for tag, _ in tags[:30]:
            parts.append(tag.replace(' ', '_'))
        
        return ", ".join(parts)
    
    def _fallback_caption(self, image_path: Path) -> str:
        """Fallback using basic analysis."""
        parts = []
        if self.trigger:
            parts.append(self.trigger)
        parts.append("1person")
        parts.append("photo")
        return ", ".join(parts)


class TemplateCaptioner:
    """
    Template-based captioner with NSFW templates.
    Best for: Consistent formatting, semi-automated workflow
    """
    
    TEMPLATES = {
        "flux_explicit": {
            "prefix": "{trigger}, ",
            "body": "{gender} with {hair_color} hair, {body_type} body, {clothing_state}, {pose}, {expression}, {setting}, {lighting}",
            "fields": {
                "gender": ["woman", "man", "person"],
                "hair_color": ["brown", "blonde", "black", "red", "dark"],
                "body_type": ["slim", "athletic", "curvy", "average"],
                "clothing_state": ["nude", "topless", "in lingerie", "partially undressed"],
                "pose": ["lying on bed", "standing", "sitting", "kneeling", "on all fours"],
                "expression": ["seductive expression", "relaxed", "aroused", "playful smile"],
                "setting": ["bedroom", "bathroom", "studio", "outdoor"],
                "lighting": ["soft lighting", "natural light", "dramatic lighting", "warm ambient light"]
            }
        },
        "pony_explicit": {
            "prefix": "score_9, score_8_up, rating_explicit, source_anime, {trigger}, ",
            "body": "1{gender}, solo, {body_tags}, {clothing_tags}, {pose_tags}, {expression_tags}, {setting_tags}",
            "fields": {
                "gender": ["girl", "boy"],
                "body_tags": ["medium_breasts", "large_breasts", "small_breasts", "muscular", "slim"],
                "clothing_tags": ["nude", "topless", "bottomless", "lingerie", "underwear"],
                "pose_tags": ["lying", "standing", "sitting", "kneeling", "all_fours", "spread_legs"],
                "expression_tags": ["blush", "smile", "embarrassed", "aroused", "ahegao"],
                "setting_tags": ["bedroom", "bathroom", "outdoors", "indoors"]
            }
        },
        "wan_motion": {
            "prefix": "{trigger}, ",
            "body": "{subject} {action}, {motion_detail}, {body_state}, {expression}, {setting}, {camera}",
            "fields": {
                "subject": ["woman", "man", "person"],
                "action": ["undressing slowly", "walking sensually", "dancing", "reclining", "posing"],
                "motion_detail": ["smooth movement", "gradual reveal", "gentle swaying", "slow transition"],
                "body_state": ["nude", "partially clothed", "in lingerie"],
                "expression": ["seductive gaze", "relaxed", "playful"],
                "setting": ["bedroom", "studio", "bathroom"],
                "camera": ["medium shot", "full body", "close-up", "tracking shot"]
            }
        }
    }
    
    def __init__(self, trigger: str = "", template_type: str = "flux_explicit"):
        self.trigger = trigger
        self.template = self.TEMPLATES.get(template_type, self.TEMPLATES["flux_explicit"])
    
    def caption_interactive(self, image_path: Path) -> str:
        """Interactive template filling."""
        from PIL import Image
        
        print(f"\n--- {image_path.name} ---")
        
        # Show image info
        try:
            with Image.open(image_path) as img:
                print(f"Size: {img.size[0]}x{img.size[1]}")
        except:
            pass
        
        values = {"trigger": self.trigger}
        
        for field, options in self.template["fields"].items():
            print(f"\n{field}: {', '.join(f'[{i}]{o}' for i, o in enumerate(options))}")
            choice = input(f"Select {field} [0-{len(options)-1}] or type custom: ").strip()
            
            if choice.isdigit() and int(choice) < len(options):
                values[field] = options[int(choice)]
            elif choice:
                values[field] = choice
            else:
                values[field] = options[0]
        
        prefix = self.template["prefix"].format(**values)
        body = self.template["body"].format(**values)
        
        return prefix + body
    
    def caption_auto(self, image_path: Path, defaults: Dict = None) -> str:
        """Automated with defaults."""
        values = {"trigger": self.trigger}
        defaults = defaults or {}
        
        for field, options in self.template["fields"].items():
            values[field] = defaults.get(field, options[0])
        
        prefix = self.template["prefix"].format(**values)
        body = self.template["body"].format(**values)
        
        return prefix + body


class ManualNSFWReviewer:
    """Interactive NSFW caption review and editing."""
    
    # NSFW tag suggestions for quick entry
    SUGGESTIONS = {
        "body": ["nude", "topless", "bottomless", "lingerie", "naked"],
        "pose": ["lying", "standing", "sitting", "kneeling", "all_fours", "spread_legs", "bent_over"],
        "expression": ["seductive", "aroused", "blush", "ahegao", "orgasm", "moaning"],
        "action": ["masturbating", "touching", "posing", "undressing"],
        "camera": ["close-up", "full_body", "pov", "from_behind", "from_below"],
    }
    
    def __init__(self, input_dir: Path, trigger: str = "", format_type: str = "flux"):
        self.input_dir = input_dir
        self.trigger = trigger
        self.format_type = format_type
    
    def review(self):
        """Interactive review with suggestions."""
        images = get_image_files(self.input_dir)
        total = len(images)
        
        print(f"\n=== NSFW Caption Review ({total} images) ===")
        print("Commands: [Enter] keep, [e] edit, [s] skip, [t] show tags, [q] quit\n")
        
        for i, img_path in enumerate(images, 1):
            caption_path = img_path.with_suffix('.txt')
            
            current = caption_path.read_text().strip() if caption_path.exists() else ""
            
            print(f"\n[{i}/{total}] {img_path.name}")
            print(f"Current: {current[:80]}..." if len(current) > 80 else f"Current: {current}")
            
            action = input("Action [Enter/e/s/t/q]: ").strip().lower()
            
            if action == 'q':
                break
            elif action == 's':
                continue
            elif action == 't':
                self._show_suggestions()
                action = input("Action [Enter/e/s]: ").strip().lower()
            
            if action == 'e':
                if self.format_type == "pony":
                    new_caption = self._edit_pony(current)
                else:
                    new_caption = self._edit_flux(current)
                
                if new_caption:
                    caption_path.write_text(new_caption)
                    print(f"Saved: {new_caption[:60]}...")
    
    def _show_suggestions(self):
        """Display tag suggestions."""
        print("\n--- NSFW Tag Suggestions ---")
        for category, tags in self.SUGGESTIONS.items():
            print(f"{category}: {', '.join(tags)}")
        print()
    
    def _edit_flux(self, current: str) -> str:
        """Edit in FLUX natural language format."""
        print(f"\nCurrent: {current}")
        print(f"Format: {self.trigger}, [description], [body], [pose], [expression], [setting]")
        new = input("New caption: ").strip()
        
        if new and not new.startswith(self.trigger):
            new = f"{self.trigger}, {new}"
        
        return new
    
    def _edit_pony(self, current: str) -> str:
        """Edit in Pony booru tag format."""
        print(f"\nCurrent: {current}")
        print("Format: score_9, score_8_up, rating_X, source_anime, trigger, [tags...]")
        new = input("New tags (comma-separated): ").strip()
        
        if new:
            if not new.startswith("score_"):
                new = f"score_9, score_8_up, rating_explicit, source_anime, {self.trigger}, {new}"
        
        return new


def main():
    parser = argparse.ArgumentParser(
        description="NSFW Caption Generator for LoRA Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Methods:
  wd_tagger  - Booru-style tags with NSFW (best for Pony/SDXL)
  joytag     - Open NSFW-aware tagger
  template   - Semi-automated with templates
  review     - Interactive editing with suggestions

Examples:
  # WD Tagger for Pony NSFW
  python nsfw_caption_generator.py -i ./dataset -m wd_tagger -t sks_character

  # Template-based for FLUX
  python nsfw_caption_generator.py -i ./dataset -m template --template flux_explicit -t sks_person

  # Interactive review
  python nsfw_caption_generator.py -i ./dataset -m review -t sks_person --format flux
        """
    )
    
    parser.add_argument("--input", "-i", type=Path, required=True,
                        help="Input directory with images")
    parser.add_argument("--method", "-m", 
                        choices=["wd_tagger", "joytag", "template", "review"],
                        default="wd_tagger", help="Captioning method")
    parser.add_argument("--trigger", "-t", type=str, default="",
                        help="Trigger word")
    parser.add_argument("--threshold", type=float, default=0.35,
                        help="Tag threshold (0.0-1.0)")
    parser.add_argument("--template", type=str, default="flux_explicit",
                        choices=["flux_explicit", "pony_explicit", "wan_motion"],
                        help="Template type for template method")
    parser.add_argument("--format", type=str, default="flux",
                        choices=["flux", "pony", "wan"],
                        help="Output format for review method")
    parser.add_argument("--include-rating", action="store_true",
                        help="Include rating tags (WD Tagger)")
    parser.add_argument("--interactive", action="store_true",
                        help="Interactive mode for template method")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing captions")
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview without saving")
    
    args = parser.parse_args()
    
    if not args.input.exists():
        print(f"ERROR: Directory not found: {args.input}")
        sys.exit(1)
    
    # Handle review mode
    if args.method == "review":
        reviewer = ManualNSFWReviewer(args.input, args.trigger, args.format)
        reviewer.review()
        return
    
    # Get images
    images = get_image_files(args.input)
    print(f"Found {len(images)} images")
    
    if not images:
        sys.exit(1)
    
    # Create captioner
    if args.method == "wd_tagger":
        captioner = WDTaggerNSFW(
            trigger=args.trigger,
            threshold=args.threshold,
            include_rating=args.include_rating
        )
    elif args.method == "joytag":
        captioner = JoyTagCaptioner(
            trigger=args.trigger,
            threshold=args.threshold
        )
    elif args.method == "template":
        captioner = TemplateCaptioner(
            trigger=args.trigger,
            template_type=args.template
        )
    
    # Process
    processed = 0
    for img_path in images:
        caption_path = img_path.with_suffix('.txt')
        
        if caption_path.exists() and not args.overwrite:
            continue
        
        try:
            if args.method == "template" and args.interactive:
                caption = captioner.caption_interactive(img_path)
            elif args.method == "template":
                caption = captioner.caption_auto(img_path)
            else:
                caption = captioner.caption(img_path)
            
            if args.dry_run:
                print(f"{img_path.name}: {caption[:80]}...")
            else:
                caption_path.write_text(caption)
                processed += 1
                print(f"[{processed}] {img_path.name}")
                
        except Exception as e:
            print(f"ERROR {img_path.name}: {e}")
    
    print(f"\nProcessed: {processed} images")


if __name__ == "__main__":
    main()
