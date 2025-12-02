#!/usr/bin/env python3
"""
LoRA Optimizer Tool
Reduce LoRA size through rank reduction and weight pruning
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
from safetensors.torch import load_file, save_file


class LoRAOptimizer:
    """
    LoRA Optimization Techniques
    
    RANK REDUCTION (SVD Truncation):
    - Reconstructs the full delta weights from LoRA factors
    - Applies SVD and keeps only top-k singular values
    - Re-creates smaller LoRA factors
    - Reduces file size while preserving most important features
    
    WEIGHT PRUNING:
    - Identifies weights with smallest magnitudes
    - Sets them to zero (or removes them)
    - Reduces effective complexity
    - Can improve generalization
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
    
    def analyze(self, lora_path: str) -> Dict:
        """Analyze a LoRA file and return statistics."""
        state = load_file(lora_path)
        
        # Count layers and collect ranks
        ranks = []
        layer_count = 0
        total_params = 0
        
        for key in state.keys():
            total_params += state[key].numel()
            if 'lora_down' in key:
                layer_count += 1
                ranks.append(state[key].shape[0])
        
        return {
            "file": lora_path,
            "layers": layer_count,
            "ranks": ranks,
            "min_rank": min(ranks) if ranks else 0,
            "max_rank": max(ranks) if ranks else 0,
            "avg_rank": sum(ranks) / len(ranks) if ranks else 0,
            "total_params": total_params,
            "file_size_mb": os.path.getsize(lora_path) / (1024 * 1024),
        }
    
    def reduce_rank(
        self,
        input_path: str,
        output_path: str,
        target_rank: int
    ) -> None:
        """
        Reduce LoRA rank through SVD truncation.
        
        How it works:
        1. For each LoRA layer pair (up, down):
           - Reconstruct delta: delta_W = up @ down
           - Apply SVD: U, S, Vh = svd(delta_W)
           - Keep top target_rank singular values
           - Create smaller factors
        2. Save optimized LoRA
        
        This preserves the most important directions while reducing size.
        """
        print(f"\n=== RANK REDUCTION ===")
        print(f"Target rank: {target_rank}")
        print(f"Input: {input_path}")
        print(f"Output: {output_path}\n")
        
        state = load_file(input_path)
        
        # Analyze current ranks
        current_ranks = []
        for key in state.keys():
            if 'lora_down' in key:
                current_ranks.append(state[key].shape[0])
        
        print(f"Current ranks: min={min(current_ranks)}, max={max(current_ranks)}, avg={sum(current_ranks)/len(current_ranks):.1f}")
        
        optimized_state = {}
        processed = set()
        reduction_count = 0
        
        for key in list(state.keys()):
            if 'lora_down' in key:
                base_key = key.replace('.lora_down.weight', '')
                if base_key in processed:
                    continue
                processed.add(base_key)
                
                down_key = f"{base_key}.lora_down.weight"
                up_key = f"{base_key}.lora_up.weight"
                
                if down_key not in state or up_key not in state:
                    if down_key in state:
                        optimized_state[down_key] = state[down_key]
                    if up_key in state:
                        optimized_state[up_key] = state[up_key]
                    continue
                
                down = state[down_key].float().to(self.device)
                up = state[up_key].float().to(self.device)
                current_rank = down.shape[0]
                
                if current_rank <= target_rank:
                    # Already at or below target rank
                    optimized_state[down_key] = state[down_key]
                    optimized_state[up_key] = state[up_key]
                    continue
                
                # Reconstruct and decompose
                delta = up @ down
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                
                # Truncate
                U = U[:, :target_rank]
                S = S[:target_rank]
                Vh = Vh[:target_rank, :]
                
                # Compute energy retained
                total_energy = (state[down_key].float() ** 2).sum().sqrt()
                retained_energy = S.sum() / (state[up_key].float() @ state[down_key].float()).abs().sum().sqrt()
                
                # Create new factors
                sqrt_S = torch.sqrt(S)
                new_down = torch.diag(sqrt_S) @ Vh
                new_up = U @ torch.diag(sqrt_S)
                
                optimized_state[down_key] = new_down.cpu().to(torch.float16)
                optimized_state[up_key] = new_up.cpu().to(torch.float16)
                reduction_count += 1
            
            elif 'lora_up' not in key and 'lora_down' not in key:
                # Keep other weights (alpha, etc.)
                optimized_state[key] = state[key]
        
        print(f"Reduced {reduction_count} layers to rank {target_rank}")
        
        # Save
        save_file(optimized_state, output_path)
        
        # Report size change
        original_size = os.path.getsize(input_path) / (1024 * 1024)
        new_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"\nSize: {original_size:.2f} MB → {new_size:.2f} MB ({100*new_size/original_size:.1f}%)")
        print(f"✓ Saved: {output_path}")
    
    def prune_weights(
        self,
        input_path: str,
        output_path: str,
        prune_ratio: float = 0.2
    ) -> None:
        """
        Prune small magnitude weights.
        
        How it works:
        1. For each weight tensor in the LoRA
        2. Calculate magnitude threshold at (prune_ratio) percentile
        3. Zero out weights below threshold
        4. Save pruned LoRA
        
        This can improve generalization and reduce noise.
        """
        print(f"\n=== WEIGHT PRUNING ===")
        print(f"Prune ratio: {prune_ratio} ({prune_ratio*100:.0f}% smallest weights)")
        print(f"Input: {input_path}")
        print(f"Output: {output_path}\n")
        
        state = load_file(input_path)
        pruned_state = {}
        
        total_original = 0
        total_pruned = 0
        
        for key, tensor in state.items():
            original_count = (tensor != 0).sum().item()
            total_original += original_count
            
            if 'lora_' in key:  # Only prune LoRA weights
                flat = tensor.float().abs().flatten()
                threshold = torch.quantile(flat[flat > 0], prune_ratio) if (flat > 0).any() else 0
                
                pruned = tensor.clone()
                pruned[tensor.abs() < threshold] = 0
                pruned_state[key] = pruned.to(tensor.dtype)
                
                pruned_count = (pruned != 0).sum().item()
                total_pruned += original_count - pruned_count
            else:
                pruned_state[key] = tensor
        
        save_file(pruned_state, output_path)
        
        print(f"Pruned {total_pruned:,} weights ({100*total_pruned/total_original:.1f}%)")
        print(f"✓ Saved: {output_path}")
    
    def quantize(
        self,
        input_path: str,
        output_path: str,
        dtype: str = "fp16"
    ) -> None:
        """
        Quantize LoRA weights to lower precision.
        
        Options:
        - fp16: Half precision (default for most LoRAs)
        - bf16: Brain float 16 (better range, less precision)
        - fp32: Full precision (for debugging)
        """
        print(f"\n=== QUANTIZATION ===")
        print(f"Target dtype: {dtype}")
        print(f"Input: {input_path}")
        print(f"Output: {output_path}\n")
        
        dtype_map = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }
        
        if dtype not in dtype_map:
            print(f"ERROR: Unknown dtype {dtype}. Use: fp16, bf16, fp32")
            sys.exit(1)
        
        target_dtype = dtype_map[dtype]
        
        state = load_file(input_path)
        quantized_state = {}
        
        for key, tensor in state.items():
            quantized_state[key] = tensor.to(target_dtype)
        
        save_file(quantized_state, output_path)
        
        original_size = os.path.getsize(input_path) / (1024 * 1024)
        new_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"Size: {original_size:.2f} MB → {new_size:.2f} MB")
        print(f"✓ Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Optimize LoRA models through rank reduction and pruning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Analyze a LoRA
  python lora_optimizer.py --analyze lora.safetensors

  # Reduce rank to 32
  python lora_optimizer.py --reduce-rank lora.safetensors -o optimized.safetensors --target-rank 32

  # Prune 20% smallest weights
  python lora_optimizer.py --prune lora.safetensors -o pruned.safetensors --prune-ratio 0.2

  # Quantize to fp16
  python lora_optimizer.py --quantize lora.safetensors -o quantized.safetensors --dtype fp16
        """
    )
    
    parser.add_argument("--analyze", "-a", type=str,
                        help="Analyze a LoRA file")
    parser.add_argument("--reduce-rank", "-r", type=str,
                        help="Input LoRA for rank reduction")
    parser.add_argument("--prune", "-p", type=str,
                        help="Input LoRA for weight pruning")
    parser.add_argument("--quantize", "-q", type=str,
                        help="Input LoRA for quantization")
    parser.add_argument("--output", "-o", type=str,
                        help="Output path")
    parser.add_argument("--target-rank", type=int, default=32,
                        help="Target rank for reduction (default: 32)")
    parser.add_argument("--prune-ratio", type=float, default=0.2,
                        help="Ratio of weights to prune (default: 0.2)")
    parser.add_argument("--dtype", type=str, default="fp16",
                        choices=["fp16", "bf16", "fp32"],
                        help="Target dtype for quantization (default: fp16)")
    
    args = parser.parse_args()
    
    optimizer = LoRAOptimizer()
    
    if args.analyze:
        if not os.path.exists(args.analyze):
            print(f"ERROR: File not found: {args.analyze}")
            sys.exit(1)
        
        stats = optimizer.analyze(args.analyze)
        print("\n=== LoRA Analysis ===")
        print(f"File: {stats['file']}")
        print(f"Size: {stats['file_size_mb']:.2f} MB")
        print(f"Layers: {stats['layers']}")
        print(f"Rank: min={stats['min_rank']}, max={stats['max_rank']}, avg={stats['avg_rank']:.1f}")
        print(f"Total parameters: {stats['total_params']:,}")
    
    elif args.reduce_rank:
        if not args.output:
            print("ERROR: --output required for rank reduction")
            sys.exit(1)
        optimizer.reduce_rank(args.reduce_rank, args.output, args.target_rank)
    
    elif args.prune:
        if not args.output:
            print("ERROR: --output required for pruning")
            sys.exit(1)
        optimizer.prune_weights(args.prune, args.output, args.prune_ratio)
    
    elif args.quantize:
        if not args.output:
            print("ERROR: --output required for quantization")
            sys.exit(1)
        optimizer.quantize(args.quantize, args.output, args.dtype)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
