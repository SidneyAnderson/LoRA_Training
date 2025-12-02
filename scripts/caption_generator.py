#!/usr/bin/env python3
"""
Caption Generator for LoRA Training
Supports multiple captioning methods: BLIP-2, Florence-2, WD Tagger, Manual Review
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional
import json

# Image extensions to process
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def get_image_files(directory: Path) -> List[Path]:
    """Get all image files in directory recursively."""
    images = []
    for ext in IMAGE_EXTENSIONS:
        images.extend(directory.rglob(f'*{ext}'))
        images.extend(directory.rglob(f'*{ext.upper()}'))
    return sorted(images)


class BaseCaptioner:
    """Base class for captioning methods."""
    
    def __init__(self, trigger: str = "", prefix: str = "", suffix: str = ""):
        self.trigger = trigger
        self.prefix = prefix
        self.suffix = suffix
    
    def format_caption(self, raw_caption: str) -> str:
        """Format caption with trigger word and pre/suffixes."""
        parts = []
        if self.trigger:
            parts.append(self.trigger)
        if self.prefix:
            parts.append(self.prefix)
        parts.append(raw_caption.strip())
        if self.suffix:
            parts.append(self.suffix)
        return ", ".join(parts)
    
    def caption(self, image_path: Path) -> str:
        raise NotImplementedError


class BLIP2Captioner(BaseCaptioner):
    """BLIP-2 captioning for natural language descriptions."""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.model = None
        self.processor = None
    
    def load_model(self):
        if self.model is not None:
            return
        
        print("Loading BLIP-2 model...")
        try:
            from transformers import Blip2Processor, Blip2ForConditionalGeneration
            import torch
            
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
            self.model = Blip2ForConditionalGeneration.from_pretrained(
                "Salesforce/blip2-opt-2.7b",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            ).to(self.device)
            print(f"BLIP-2 loaded on {self.device}")
        except ImportError:
            print("ERROR: Install transformers: pip install transformers")
            sys.exit(1)
    
    def caption(self, image_path: Path) -> str:
        from PIL import Image
        import torch
        
        self.load_model()
        
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(image, return_tensors="pt").to(self.device, torch.float16)
        
        generated_ids = self.model.generate(**inputs, max_new_tokens=100)
        raw_caption = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        
        return self.format_caption(raw_caption)


class Florence2Captioner(BaseCaptioner):
    """Florence-2 captioning for detailed descriptions."""
    
    def __init__(self, detail_level: str = "normal", **kwargs):
        super().__init__(**kwargs)
        self.detail_level = detail_level
        self.model = None
        self.processor = None
    
    def load_model(self):
        if self.model is not None:
            return
        
        print("Loading Florence-2 model...")
        try:
            from transformers import AutoProcessor, AutoModelForCausalLM
            import torch
            
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            model_id = "microsoft/Florence-2-large"
            
            self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                trust_remote_code=True
            ).to(self.device)
            print(f"Florence-2 loaded on {self.device}")
        except ImportError:
            print("ERROR: Install transformers: pip install transformers")
            sys.exit(1)
    
    def caption(self, image_path: Path) -> str:
        from PIL import Image
        import torch
        
        self.load_model()
        
        image = Image.open(image_path).convert("RGB")
        
        # Task selection based on detail level
        if self.detail_level == "high":
            task = "<MORE_DETAILED_CAPTION>"
        elif self.detail_level == "low":
            task = "<CAPTION>"
        else:
            task = "<DETAILED_CAPTION>"
        
        inputs = self.processor(text=task, images=image, return_tensors="pt").to(self.device)
        
        generated_ids = self.model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=256,
            num_beams=3
        )
        
        raw_caption = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        # Florence outputs task prefix, remove it
        raw_caption = raw_caption.replace(task, "").strip()
        
        return self.format_caption(raw_caption)


class WDTaggerCaptioner(BaseCaptioner):
    """WD Tagger for booru-style tags (SDXL/Pony)."""
    
    def __init__(self, threshold: float = 0.35, **kwargs):
        super().__init__(**kwargs)
        self.threshold = threshold
        self.model = None
    
    def load_model(self):
        if self.model is not None:
            return
        
        print("Loading WD Tagger model...")
        try:
            import timm
            import torch
            from huggingface_hub import hf_hub_download
            import pandas as pd
            
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Download model and tags
            model_path = hf_hub_download("SmilingWolf/wd-swinv2-tagger-v3", "model.onnx")
            tags_path = hf_hub_download("SmilingWolf/wd-swinv2-tagger-v3", "selected_tags.csv")
            
            # Load tags
            self.tags_df = pd.read_csv(tags_path)
            self.tag_names = self.tags_df['name'].tolist()
            self.tag_categories = self.tags_df['category'].tolist()
            
            # Load ONNX model
            import onnxruntime as ort
            self.session = ort.InferenceSession(model_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            
            print(f"WD Tagger loaded")
        except ImportError as e:
            print(f"ERROR: Missing dependencies: {e}")
            print("Install: pip install timm onnxruntime-gpu pandas")
            sys.exit(1)
    
    def caption(self, image_path: Path) -> str:
        from PIL import Image
        import numpy as np
        
        self.load_model()
        
        # Preprocess image
        image = Image.open(image_path).convert("RGB")
        image = image.resize((448, 448), Image.LANCZOS)
        image_array = np.array(image).astype(np.float32)
        image_array = image_array[:, :, ::-1]  # RGB to BGR
        image_array = np.expand_dims(image_array, 0)
        
        # Run inference
        input_name = self.session.get_inputs()[0].name
        output_name = self.session.get_outputs()[0].name
        probs = self.session.run([output_name], {input_name: image_array})[0][0]
        
        # Get tags above threshold
        tags = []
        for i, prob in enumerate(probs):
            if prob > self.threshold and self.tag_categories[i] != 9:  # Skip rating tags
                tag = self.tag_names[i].replace('_', ' ')
                tags.append(tag)
        
        raw_caption = ", ".join(tags[:30])  # Limit to 30 tags
        return self.format_caption(raw_caption)


class ManualReviewer:
    """Interactive caption review and editing."""
    
    def __init__(self, input_dir: Path):
        self.input_dir = input_dir
    
    def review(self):
        """Interactive review of existing captions."""
        from PIL import Image
        
        images = get_image_files(self.input_dir)
        total = len(images)
        
        print(f"\nReviewing {total} images...")
        print("Commands: [Enter] keep, [e] edit, [s] skip, [q] quit\n")
        
        for i, img_path in enumerate(images, 1):
            caption_path = img_path.with_suffix('.txt')
            
            current_caption = ""
            if caption_path.exists():
                current_caption = caption_path.read_text().strip()
            
            print(f"\n[{i}/{total}] {img_path.name}")
            print(f"Caption: {current_caption[:100]}..." if len(current_caption) > 100 else f"Caption: {current_caption}")
            
            try:
                # Try to display image info
                with Image.open(img_path) as img:
                    print(f"Size: {img.size[0]}x{img.size[1]}")
            except:
                pass
            
            action = input("Action [Enter/e/s/q]: ").strip().lower()
            
            if action == 'q':
                print("Quitting review...")
                break
            elif action == 's':
                continue
            elif action == 'e':
                new_caption = input("New caption: ").strip()
                if new_caption:
                    caption_path.write_text(new_caption)
                    print(f"Updated: {caption_path.name}")
            # Enter = keep current


def main():
    parser = argparse.ArgumentParser(description="Caption Generator for LoRA Training")
    
    parser.add_argument("--input", "-i", type=Path, required=True,
                        help="Input directory containing images")
    parser.add_argument("--method", "-m", choices=["blip2", "florence2", "wd_tagger", "review"],
                        default="blip2", help="Captioning method")
    parser.add_argument("--trigger", "-t", type=str, default="",
                        help="Trigger word to prepend to captions")
    parser.add_argument("--prefix", type=str, default="",
                        help="Text to add after trigger, before caption")
    parser.add_argument("--suffix", type=str, default="",
                        help="Text to add at end of caption")
    parser.add_argument("--detail", choices=["low", "normal", "high"], default="normal",
                        help="Detail level for Florence-2")
    parser.add_argument("--threshold", type=float, default=0.35,
                        help="Tag threshold for WD Tagger (0.0-1.0)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing caption files")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would be done without writing files")
    
    args = parser.parse_args()
    
    if not args.input.exists():
        print(f"ERROR: Input directory not found: {args.input}")
        sys.exit(1)
    
    # Handle manual review mode
    if args.method == "review":
        reviewer = ManualReviewer(args.input)
        reviewer.review()
        return
    
    # Get images
    images = get_image_files(args.input)
    print(f"Found {len(images)} images in {args.input}")
    
    if not images:
        print("No images found!")
        sys.exit(1)
    
    # Create captioner
    kwargs = {
        "trigger": args.trigger,
        "prefix": args.prefix,
        "suffix": args.suffix,
    }
    
    if args.method == "blip2":
        captioner = BLIP2Captioner(**kwargs)
    elif args.method == "florence2":
        captioner = Florence2Captioner(detail_level=args.detail, **kwargs)
    elif args.method == "wd_tagger":
        captioner = WDTaggerCaptioner(threshold=args.threshold, **kwargs)
    
    # Process images
    processed = 0
    skipped = 0
    
    for img_path in images:
        caption_path = img_path.with_suffix('.txt')
        
        # Skip if exists and not overwriting
        if caption_path.exists() and not args.overwrite:
            skipped += 1
            continue
        
        try:
            caption = captioner.caption(img_path)
            
            if args.dry_run:
                print(f"\n{img_path.name}:")
                print(f"  {caption[:100]}...")
            else:
                caption_path.write_text(caption)
                processed += 1
                print(f"[{processed}] {img_path.name}")
                
        except Exception as e:
            print(f"ERROR processing {img_path.name}: {e}")
    
    print(f"\nComplete! Processed: {processed}, Skipped: {skipped}")


if __name__ == "__main__":
    main()
