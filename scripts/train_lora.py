#!/usr/bin/env python3
"""
Unified LoRA Training Launcher
Handles FLUX and SDXL training with config validation
"""

import argparse
import os
import sys
import subprocess
from pathlib import Path
import tomli
import yaml


def load_config(config_path: Path) -> dict:
    """Load config from YAML or TOML file."""
    content = config_path.read_text()
    
    if config_path.suffix in ('.yaml', '.yml'):
        return yaml.safe_load(content)
    elif config_path.suffix == '.toml':
        return tomli.loads(content)
    else:
        # Try YAML first, then TOML
        try:
            return yaml.safe_load(content)
        except:
            return tomli.loads(content)


def validate_config(config: dict, model_type: str) -> list:
    """Validate config and return list of issues."""
    issues = []
    
    # Check required sections
    required_sections = ['model_arguments', 'dataset_arguments', 'training_arguments']
    for section in required_sections:
        if section not in config:
            issues.append(f"Missing required section: {section}")
    
    if 'model_arguments' in config:
        model_args = config['model_arguments']
        
        # Check model path
        model_path = model_args.get('pretrained_model_name_or_path', '')
        if model_path and not model_path.startswith(('http', 'stabilityai/', 'black-forest-labs/')):
            if not Path(model_path).exists():
                issues.append(f"Model not found: {model_path}")
        
        # FLUX-specific checks
        if model_type == 'flux':
            for key in ['ae', 'clip_l', 't5xxl']:
                if key in model_args:
                    path = model_args[key]
                    if not path.startswith('http') and not Path(path).exists():
                        issues.append(f"{key} not found: {path}")
    
    if 'dataset_arguments' in config:
        dataset_args = config['dataset_arguments']
        
        # Check dataset directory
        train_dir = dataset_args.get('train_data_dir', '')
        if train_dir and not Path(train_dir).exists():
            issues.append(f"Training data directory not found: {train_dir}")
        
        # Check output directory parent
        output_dir = dataset_args.get('output_dir', '')
        if output_dir:
            output_path = Path(output_dir)
            if not output_path.parent.exists():
                issues.append(f"Output directory parent doesn't exist: {output_path.parent}")
    
    return issues


def build_command(config: dict, model_type: str) -> list:
    """Build the training command from config."""
    
    # Determine script to use
    if model_type == 'flux':
        script = 'flux_train_network.py'
    else:
        script = 'sdxl_train_network.py'
    
    cmd = ['python', script]
    
    # Add all arguments from config
    for section_name, section in config.items():
        if not isinstance(section, dict):
            continue
        
        for key, value in section.items():
            arg_name = f"--{key}"
            
            if isinstance(value, bool):
                if value:
                    cmd.append(arg_name)
            elif isinstance(value, list):
                if key == 'optimizer_args':
                    for opt_arg in value:
                        cmd.extend(['--optimizer_args', str(opt_arg)])
                elif key == 'sample_prompts':
                    for prompt in value:
                        cmd.extend(['--sample_prompts', prompt])
                elif key == 'resolution':
                    cmd.extend([arg_name, ','.join(map(str, value))])
                else:
                    cmd.extend([arg_name] + [str(v) for v in value])
            else:
                cmd.extend([arg_name, str(value)])
    
    return cmd


def estimate_training_time(config: dict) -> dict:
    """Estimate training time based on config."""
    training_args = config.get('training_arguments', {})
    dataset_args = config.get('dataset_arguments', {})
    
    steps = training_args.get('max_train_steps', 1000)
    batch_size = training_args.get('train_batch_size', 1)
    grad_accum = training_args.get('gradient_accumulation_steps', 1)
    
    # Rough estimates (seconds per step)
    time_per_step_flux = 2.5  # RTX 5090 / A100
    time_per_step_sdxl = 1.5
    
    effective_batch = batch_size * grad_accum
    
    return {
        "steps": steps,
        "effective_batch_size": effective_batch,
        "estimated_time_flux_minutes": (steps * time_per_step_flux) / 60,
        "estimated_time_sdxl_minutes": (steps * time_per_step_sdxl) / 60,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Unified LoRA Training Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train FLUX LoRA
  python train_lora.py --model flux --config configs/flux_face_lora.yaml

  # Train SDXL LoRA
  python train_lora.py --model sdxl --config configs/sdxl_face_lora.yaml

  # Dry run (show command without executing)
  python train_lora.py --model flux --config configs/flux_face_lora.yaml --dry-run

  # Validate config only
  python train_lora.py --model flux --config configs/flux_face_lora.yaml --validate
        """
    )
    
    parser.add_argument("--model", "-m", choices=["flux", "sdxl"],
                        required=True, help="Model type to train")
    parser.add_argument("--config", "-c", type=Path, required=True,
                        help="Path to training config file")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show command without executing")
    parser.add_argument("--validate", action="store_true",
                        help="Validate config and exit")
    parser.add_argument("--resume", type=Path,
                        help="Resume from checkpoint")
    
    args = parser.parse_args()
    
    # Check config exists
    if not args.config.exists():
        print(f"ERROR: Config not found: {args.config}")
        sys.exit(1)
    
    # Load config
    try:
        config = load_config(args.config)
    except Exception as e:
        print(f"ERROR: Failed to load config: {e}")
        sys.exit(1)
    
    print(f"=== LoRA Training Launcher ===")
    print(f"Model: {args.model.upper()}")
    print(f"Config: {args.config}")
    
    # Validate
    issues = validate_config(config, args.model)
    
    if issues:
        print(f"\n⚠️  Config Validation Issues:")
        for issue in issues:
            print(f"  - {issue}")
        
        if args.validate:
            sys.exit(1)
        
        response = input("\nContinue anyway? [y/N]: ").strip().lower()
        if response != 'y':
            sys.exit(1)
    else:
        print("✓ Config validation passed")
    
    if args.validate:
        # Show estimates and exit
        estimates = estimate_training_time(config)
        print(f"\nTraining Estimates:")
        print(f"  Steps: {estimates['steps']}")
        print(f"  Effective batch size: {estimates['effective_batch_size']}")
        print(f"  Estimated time (FLUX): ~{estimates['estimated_time_flux_minutes']:.0f} minutes")
        print(f"  Estimated time (SDXL): ~{estimates['estimated_time_sdxl_minutes']:.0f} minutes")
        sys.exit(0)
    
    # Build command
    cmd = build_command(config, args.model)
    
    # Add resume if specified
    if args.resume:
        cmd.extend(['--network_weights', str(args.resume)])
    
    print(f"\nCommand:")
    print(' '.join(cmd[:5]) + ' ...')  # Show abbreviated
    
    if args.dry_run:
        print(f"\n[DRY RUN] Full command:")
        print(' \\\n  '.join(cmd))
        sys.exit(0)
    
    # Show estimates
    estimates = estimate_training_time(config)
    print(f"\nEstimated time: ~{estimates['estimated_time_flux_minutes' if args.model == 'flux' else 'estimated_time_sdxl_minutes']:.0f} minutes")
    
    # Confirm
    response = input("\nStart training? [Y/n]: ").strip().lower()
    if response == 'n':
        print("Cancelled.")
        sys.exit(0)
    
    # Execute
    print(f"\n{'='*50}")
    print("Starting training...")
    print(f"{'='*50}\n")
    
    try:
        result = subprocess.run(cmd, check=True)
        print(f"\n✓ Training complete!")
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Training failed with exit code {e.returncode}")
        sys.exit(e.returncode)
    except KeyboardInterrupt:
        print(f"\n\nTraining interrupted by user")
        sys.exit(130)


if __name__ == "__main__":
    main()
