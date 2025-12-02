#!/usr/bin/env python3
"""
Dataset Preparation Tool for LoRA Training
Handles image organization, resizing, and quality checks
"""

import argparse
import os
import sys
import shutil
from pathlib import Path
from typing import List, Optional, Tuple
import hashlib

from PIL import Image
import json


# Supported image formats
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def get_image_files(directory: Path) -> List[Path]:
    """Get all image files in directory."""
    images = []
    for ext in IMAGE_EXTENSIONS:
        images.extend(directory.glob(f'*{ext}'))
        images.extend(directory.glob(f'*{ext.upper()}'))
    return sorted(images)


def compute_hash(image_path: Path) -> str:
    """Compute perceptual hash for duplicate detection."""
    from PIL import Image
    import imagehash
    try:
        with Image.open(image_path) as img:
            return str(imagehash.phash(img))
    except:
        return hashlib.md5(image_path.read_bytes()).hexdigest()[:16]


def check_image_quality(image_path: Path) -> dict:
    """Check image quality metrics."""
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            
            return {
                "valid": True,
                "width": width,
                "height": height,
                "aspect_ratio": width / height,
                "megapixels": (width * height) / 1_000_000,
                "mode": img.mode,
                "format": img.format,
            }
    except Exception as e:
        return {
            "valid": False,
            "error": str(e)
        }


class DatasetPreparer:
    """Prepare datasets for LoRA training."""
    
    def __init__(
        self,
        input_dir: Path,
        output_dir: Path,
        trigger: str,
        model_type: str = "flux",
        repeats: int = 40
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.trigger = trigger
        self.model_type = model_type
        self.repeats = repeats
    
    def analyze(self) -> dict:
        """Analyze input directory and report statistics."""
        images = get_image_files(self.input_dir)
        
        if not images:
            return {"error": "No images found"}
        
        stats = {
            "total_images": len(images),
            "quality_issues": [],
            "duplicates": [],
            "resolutions": {},
            "formats": {},
        }
        
        hashes = {}
        
        for img_path in images:
            quality = check_image_quality(img_path)
            
            if not quality["valid"]:
                stats["quality_issues"].append({
                    "file": img_path.name,
                    "issue": quality["error"]
                })
                continue
            
            # Track resolutions
            res_key = f"{quality['width']}x{quality['height']}"
            stats["resolutions"][res_key] = stats["resolutions"].get(res_key, 0) + 1
            
            # Track formats
            fmt = quality.get("format", "unknown")
            stats["formats"][fmt] = stats["formats"].get(fmt, 0) + 1
            
            # Check for duplicates
            try:
                img_hash = compute_hash(img_path)
                if img_hash in hashes:
                    stats["duplicates"].append({
                        "file": img_path.name,
                        "duplicate_of": hashes[img_hash]
                    })
                else:
                    hashes[img_hash] = img_path.name
            except:
                pass
        
        # Summary
        stats["valid_images"] = stats["total_images"] - len(stats["quality_issues"])
        stats["unique_images"] = stats["valid_images"] - len(stats["duplicates"])
        
        return stats
    
    def prepare(
        self,
        min_resolution: int = 512,
        max_resolution: int = 2048,
        resize_mode: str = "contain",
        remove_duplicates: bool = True,
        convert_format: str = "png"
    ) -> dict:
        """
        Prepare dataset for training.
        
        Creates the proper directory structure:
        output_dir/
        └── {repeats}_{trigger}/
            ├── image_001.png
            ├── image_001.txt  (empty, for captioning later)
            └── ...
        """
        images = get_image_files(self.input_dir)
        
        if not images:
            return {"error": "No images found"}
        
        # Create output directory structure
        dataset_dir = self.output_dir / f"{self.repeats}_{self.trigger}"
        dataset_dir.mkdir(parents=True, exist_ok=True)
        
        results = {
            "processed": 0,
            "skipped": 0,
            "errors": [],
            "output_dir": str(dataset_dir)
        }
        
        seen_hashes = set()
        
        for i, img_path in enumerate(images, 1):
            try:
                # Check quality
                quality = check_image_quality(img_path)
                if not quality["valid"]:
                    results["errors"].append(f"{img_path.name}: {quality['error']}")
                    results["skipped"] += 1
                    continue
                
                # Check for duplicates
                if remove_duplicates:
                    try:
                        img_hash = compute_hash(img_path)
                        if img_hash in seen_hashes:
                            results["skipped"] += 1
                            continue
                        seen_hashes.add(img_hash)
                    except:
                        pass
                
                # Load and process image
                with Image.open(img_path) as img:
                    # Convert to RGB if needed
                    if img.mode not in ('RGB', 'RGBA'):
                        img = img.convert('RGB')
                    elif img.mode == 'RGBA':
                        # Handle transparency
                        background = Image.new('RGB', img.size, (255, 255, 255))
                        background.paste(img, mask=img.split()[-1])
                        img = background
                    
                    width, height = img.size
                    
                    # Check minimum size
                    if width < min_resolution or height < min_resolution:
                        results["errors"].append(f"{img_path.name}: Below minimum resolution ({width}x{height})")
                        results["skipped"] += 1
                        continue
                    
                    # Resize if needed
                    if width > max_resolution or height > max_resolution:
                        if resize_mode == "contain":
                            # Scale down proportionally
                            scale = min(max_resolution / width, max_resolution / height)
                            new_width = int(width * scale)
                            new_height = int(height * scale)
                        else:  # crop
                            # Center crop to max resolution
                            new_width = min(width, max_resolution)
                            new_height = min(height, max_resolution)
                            left = (width - new_width) // 2
                            top = (height - new_height) // 2
                            img = img.crop((left, top, left + new_width, top + new_height))
                        
                        if resize_mode == "contain":
                            img = img.resize((new_width, new_height), Image.LANCZOS)
                    
                    # Save processed image
                    output_name = f"image_{i:04d}.{convert_format}"
                    output_path = dataset_dir / output_name
                    
                    if convert_format == "png":
                        img.save(output_path, "PNG", optimize=True)
                    elif convert_format == "jpg":
                        img.save(output_path, "JPEG", quality=95)
                    elif convert_format == "webp":
                        img.save(output_path, "WEBP", quality=95)
                    
                    # Create empty caption file
                    caption_path = output_path.with_suffix('.txt')
                    caption_path.write_text("")
                    
                    results["processed"] += 1
                    print(f"[{results['processed']}] {img_path.name} → {output_name}")
            
            except Exception as e:
                results["errors"].append(f"{img_path.name}: {str(e)}")
                results["skipped"] += 1
        
        return results


def main():
    parser = argparse.ArgumentParser(
        description="Prepare datasets for LoRA training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a directory
  python prepare_dataset.py --analyze ~/my_photos

  # Prepare dataset for FLUX training
  python prepare_dataset.py --input ~/my_photos --output ~/dataset --trigger sks_person --model flux

  # Prepare with specific settings
  python prepare_dataset.py --input ~/photos --output ~/dataset --trigger my_char \\
      --repeats 30 --min-res 768 --max-res 1536 --format png
        """
    )
    
    parser.add_argument("--analyze", "-a", type=Path,
                        help="Analyze a directory (no processing)")
    parser.add_argument("--input", "-i", type=Path,
                        help="Input directory with images")
    parser.add_argument("--output", "-o", type=Path,
                        help="Output directory for prepared dataset")
    parser.add_argument("--trigger", "-t", type=str,
                        help="Trigger word for the LoRA")
    parser.add_argument("--model", "-m", choices=["flux", "sdxl"],
                        default="flux", help="Target model type")
    parser.add_argument("--repeats", "-r", type=int, default=40,
                        help="Number of repeats (default: 40)")
    parser.add_argument("--min-res", type=int, default=512,
                        help="Minimum resolution (default: 512)")
    parser.add_argument("--max-res", type=int, default=2048,
                        help="Maximum resolution (default: 2048)")
    parser.add_argument("--resize", choices=["contain", "crop"],
                        default="contain", help="Resize mode for oversized images")
    parser.add_argument("--format", choices=["png", "jpg", "webp"],
                        default="png", help="Output image format")
    parser.add_argument("--keep-duplicates", action="store_true",
                        help="Keep duplicate images")
    
    args = parser.parse_args()
    
    # Install imagehash if needed for duplicate detection
    try:
        import imagehash
    except ImportError:
        print("Note: Install imagehash for better duplicate detection: pip install imagehash")
    
    if args.analyze:
        if not args.analyze.exists():
            print(f"ERROR: Directory not found: {args.analyze}")
            sys.exit(1)
        
        preparer = DatasetPreparer(args.analyze, Path("."), "temp")
        stats = preparer.analyze()
        
        print("\n=== Dataset Analysis ===")
        print(f"Directory: {args.analyze}")
        print(f"Total images: {stats.get('total_images', 0)}")
        print(f"Valid images: {stats.get('valid_images', 0)}")
        print(f"Unique images: {stats.get('unique_images', 0)}")
        
        if stats.get("duplicates"):
            print(f"\nDuplicates found: {len(stats['duplicates'])}")
            for dup in stats["duplicates"][:5]:
                print(f"  {dup['file']} = {dup['duplicate_of']}")
        
        if stats.get("quality_issues"):
            print(f"\nQuality issues: {len(stats['quality_issues'])}")
            for issue in stats["quality_issues"][:5]:
                print(f"  {issue['file']}: {issue['issue']}")
        
        print("\nResolutions:")
        for res, count in sorted(stats.get("resolutions", {}).items(), key=lambda x: -x[1])[:10]:
            print(f"  {res}: {count}")
    
    elif args.input and args.output and args.trigger:
        if not args.input.exists():
            print(f"ERROR: Input directory not found: {args.input}")
            sys.exit(1)
        
        preparer = DatasetPreparer(
            args.input,
            args.output,
            args.trigger,
            args.model,
            args.repeats
        )
        
        results = preparer.prepare(
            min_resolution=args.min_res,
            max_resolution=args.max_res,
            resize_mode=args.resize,
            remove_duplicates=not args.keep_duplicates,
            convert_format=args.format
        )
        
        print(f"\n=== Preparation Complete ===")
        print(f"Processed: {results['processed']}")
        print(f"Skipped: {results['skipped']}")
        print(f"Output: {results['output_dir']}")
        
        if results.get("errors"):
            print(f"\nErrors ({len(results['errors'])}):")
            for err in results["errors"][:10]:
                print(f"  {err}")
        
        print(f"\nNext step: Generate captions with caption_generator.py")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
