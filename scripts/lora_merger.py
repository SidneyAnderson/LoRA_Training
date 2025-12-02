#!/usr/bin/env python3
"""
LoRA Merger Tool
Merge multiple LoRA models using various methods: Add, SVD, TIES
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json

import torch
from safetensors.torch import load_file, save_file


def parse_lora_spec(spec: str) -> Tuple[str, float]:
    """Parse 'path.safetensors:0.7' format."""
    if ':' in spec:
        path, weight = spec.rsplit(':', 1)
        return path, float(weight)
    return spec, 1.0


def load_lora(path: str) -> Dict[str, torch.Tensor]:
    """Load a LoRA safetensors file."""
    print(f"Loading: {path}")
    return load_file(path)


def get_lora_keys(state_dict: Dict[str, torch.Tensor]) -> List[str]:
    """Get unique LoRA layer keys (without .lora_up/.lora_down suffix)."""
    keys = set()
    for k in state_dict.keys():
        base = k.rsplit('.', 1)[0] if 'lora_' in k else k
        keys.add(base)
    return sorted(keys)


class LoRAMerger:
    """
    LoRA Merging Methods
    
    SIMPLE ADD (Weighted Sum):
    - Multiplies each LoRA's delta weights by their ratio
    - Sums the results element-wise
    - Formula: merged = (A * weight_A) + (B * weight_B)
    - Fast but can cause interference between LoRAs
    
    SVD MERGE:
    - First merges via weighted sum
    - Reconstructs full weight matrices from LoRA factors
    - Applies SVD to re-decompose into cleaner LoRA structure
    - Can change rank during merge (compression/expansion)
    
    TIES MERGE (Task Interference Elimination):
    - Identifies conflicting weight updates across LoRAs
    - Trims small magnitude changes (noise removal)
    - Resolves sign conflicts via democratic voting
    - Merges only aligned, significant updates
    - Best for combining diverse capabilities
    """
    
    def __init__(self, device: str = "cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
    
    def merge_add(
        self,
        loras: List[Tuple[str, float]],
        output_path: str
    ) -> None:
        """
        Simple weighted addition merge.
        
        How it works:
        1. Load each LoRA's state dict
        2. For each weight tensor, multiply by the specified ratio
        3. Sum all weighted tensors element-wise
        4. Save the result
        
        Best for:
        - Combining complementary LoRAs (face + style)
        - Quick merging when LoRAs don't conflict
        """
        print("\n=== SIMPLE ADD MERGE ===")
        print("Method: Weighted sum of LoRA weights")
        print(f"Output: {output_path}\n")
        
        merged_state = {}
        
        for i, (path, weight) in enumerate(loras):
            print(f"[{i+1}/{len(loras)}] {Path(path).name} × {weight}")
            state = load_lora(path)
            
            for key, tensor in state.items():
                weighted = tensor.float() * weight
                
                if key in merged_state:
                    merged_state[key] = merged_state[key] + weighted
                else:
                    merged_state[key] = weighted
        
        # Convert back to original dtype
        for key in merged_state:
            merged_state[key] = merged_state[key].to(torch.float16)
        
        print(f"\nSaving merged LoRA ({len(merged_state)} tensors)...")
        save_file(merged_state, output_path)
        print(f"✓ Saved: {output_path}")
    
    def merge_svd(
        self,
        loras: List[Tuple[str, float]],
        output_path: str,
        new_rank: int = 64
    ) -> None:
        """
        SVD-based merge with rank adjustment.
        
        How it works:
        1. Merge LoRAs via weighted sum
        2. For each LoRA layer (lora_up @ lora_down):
           - Reconstruct full delta: delta_W = up @ down
           - Apply SVD: U, S, Vh = svd(delta_W)
           - Truncate to new_rank: keep top singular values
           - Create new factors: new_down = sqrt(S) @ Vh, new_up = U @ sqrt(S)
        3. Save re-factored LoRA
        
        Best for:
        - Reducing merged LoRA size (compression)
        - Cleaning up merged weights
        - Combining many LoRAs into one
        """
        print("\n=== SVD MERGE ===")
        print(f"Method: Re-decomposition with rank={new_rank}")
        print(f"Output: {output_path}\n")
        
        # First do weighted sum
        merged_state = {}
        for i, (path, weight) in enumerate(loras):
            print(f"[{i+1}/{len(loras)}] {Path(path).name} × {weight}")
            state = load_lora(path)
            
            for key, tensor in state.items():
                weighted = tensor.float() * weight
                if key in merged_state:
                    merged_state[key] = merged_state[key] + weighted
                else:
                    merged_state[key] = weighted
        
        print(f"\nApplying SVD re-decomposition (rank={new_rank})...")
        
        # Find LoRA layer pairs and apply SVD
        processed_layers = set()
        final_state = {}
        
        for key in list(merged_state.keys()):
            if 'lora_down' in key:
                base_key = key.replace('.lora_down.weight', '')
                if base_key in processed_layers:
                    continue
                processed_layers.add(base_key)
                
                down_key = f"{base_key}.lora_down.weight"
                up_key = f"{base_key}.lora_up.weight"
                
                if down_key not in merged_state or up_key not in merged_state:
                    # Keep as-is if pair not found
                    if down_key in merged_state:
                        final_state[down_key] = merged_state[down_key]
                    if up_key in merged_state:
                        final_state[up_key] = merged_state[up_key]
                    continue
                
                down = merged_state[down_key].to(self.device)  # (rank, in_dim)
                up = merged_state[up_key].to(self.device)      # (out_dim, rank)
                
                # Reconstruct full delta
                delta = up @ down  # (out_dim, in_dim)
                
                # Apply SVD
                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                
                # Truncate to new rank
                rank = min(new_rank, len(S))
                U = U[:, :rank]
                S = S[:rank]
                Vh = Vh[:rank, :]
                
                # Create new factors
                sqrt_S = torch.sqrt(S)
                new_down = torch.diag(sqrt_S) @ Vh  # (rank, in_dim)
                new_up = U @ torch.diag(sqrt_S)     # (out_dim, rank)
                
                final_state[down_key] = new_down.cpu().to(torch.float16)
                final_state[up_key] = new_up.cpu().to(torch.float16)
            
            elif 'lora_up' not in key and 'lora_down' not in key:
                # Non-LoRA weights (alpha, etc.)
                final_state[key] = merged_state[key].to(torch.float16)
        
        print(f"\nSaving SVD-merged LoRA ({len(final_state)} tensors)...")
        save_file(final_state, output_path)
        print(f"✓ Saved: {output_path}")
    
    def merge_ties(
        self,
        loras: List[Tuple[str, float]],
        output_path: str,
        density: float = 0.7,
        majority_sign: bool = True
    ) -> None:
        """
        TIES merge (Task Interference Elimination through Sign).
        
        How it works:
        1. Load all LoRA deltas
        2. TRIM: Zero out weights below magnitude threshold (1 - density)
        3. ELECT SIGN: For each weight position, vote on sign across LoRAs
           - If majority_sign=True, use sign that appears most
           - Weights with losing signs are zeroed
        4. MERGE: Average remaining aligned weights
        
        Best for:
        - Combining multiple diverse LoRAs (3+)
        - Preserving distinct capabilities from each LoRA
        - Reducing interference between conflicting updates
        """
        print("\n=== TIES MERGE ===")
        print(f"Method: Task Interference Elimination")
        print(f"Density: {density}, Majority Sign: {majority_sign}")
        print(f"Output: {output_path}\n")
        
        # Load all LoRAs
        all_states = []
        all_weights = []
        for i, (path, weight) in enumerate(loras):
            print(f"[{i+1}/{len(loras)}] Loading {Path(path).name}")
            all_states.append(load_lora(path))
            all_weights.append(weight)
        
        # Get all unique keys
        all_keys = set()
        for state in all_states:
            all_keys.update(state.keys())
        
        print(f"\nProcessing {len(all_keys)} weight tensors...")
        
        merged_state = {}
        
        for key in all_keys:
            # Collect tensors from all LoRAs for this key
            tensors = []
            weights = []
            for state, w in zip(all_states, all_weights):
                if key in state:
                    tensors.append(state[key].float() * w)
                    weights.append(w)
            
            if not tensors:
                continue
            
            if len(tensors) == 1:
                # Only one LoRA has this weight
                merged_state[key] = tensors[0].to(torch.float16)
                continue
            
            # Stack tensors
            stacked = torch.stack(tensors)  # (num_loras, *shape)
            
            # TRIM: Zero out small magnitude weights
            if density < 1.0:
                threshold = torch.quantile(
                    torch.abs(stacked).flatten(),
                    1.0 - density
                )
                stacked = torch.where(
                    torch.abs(stacked) >= threshold,
                    stacked,
                    torch.zeros_like(stacked)
                )
            
            # ELECT SIGN
            if majority_sign:
                # Count positive/negative signs at each position
                signs = torch.sign(stacked)
                sign_sum = signs.sum(dim=0)
                elected_sign = torch.sign(sign_sum)
                elected_sign[elected_sign == 0] = 1  # Tie-break to positive
                
                # Zero out weights with wrong sign
                for i in range(len(stacked)):
                    wrong_sign = (torch.sign(stacked[i]) != elected_sign) & (stacked[i] != 0)
                    stacked[i][wrong_sign] = 0
            
            # MERGE: Average non-zero values
            non_zero_count = (stacked != 0).sum(dim=0).float()
            non_zero_count[non_zero_count == 0] = 1  # Avoid division by zero
            merged = stacked.sum(dim=0) / non_zero_count
            
            merged_state[key] = merged.to(torch.float16)
        
        print(f"\nSaving TIES-merged LoRA ({len(merged_state)} tensors)...")
        save_file(merged_state, output_path)
        print(f"✓ Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Merge LoRA models using various methods",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Simple weighted merge
  python lora_merger.py --method add --loras face.safetensors:0.7 style.safetensors:0.3 -o merged.safetensors

  # SVD merge with rank reduction
  python lora_merger.py --method svd --loras a.safetensors b.safetensors --new-rank 32 -o merged.safetensors

  # TIES merge for multiple LoRAs
  python lora_merger.py --method ties --loras a.safetensors b.safetensors c.safetensors --density 0.7 -o merged.safetensors
        """
    )
    
    parser.add_argument("--method", "-m", choices=["add", "svd", "ties"],
                        required=True, help="Merge method")
    parser.add_argument("--loras", "-l", nargs="+", required=True,
                        help="LoRA files (format: path.safetensors:weight or path.safetensors)")
    parser.add_argument("--output", "-o", required=True,
                        help="Output path for merged LoRA")
    parser.add_argument("--new-rank", type=int, default=64,
                        help="Target rank for SVD merge (default: 64)")
    parser.add_argument("--density", type=float, default=0.7,
                        help="Density for TIES merge (0.0-1.0, default: 0.7)")
    parser.add_argument("--no-majority-sign", action="store_true",
                        help="Disable majority sign election in TIES")
    
    args = parser.parse_args()
    
    # Parse LoRA specifications
    loras = [parse_lora_spec(spec) for spec in args.loras]
    
    # Validate files exist
    for path, _ in loras:
        if not os.path.exists(path):
            print(f"ERROR: File not found: {path}")
            sys.exit(1)
    
    # Create merger and run
    merger = LoRAMerger()
    
    if args.method == "add":
        merger.merge_add(loras, args.output)
    elif args.method == "svd":
        merger.merge_svd(loras, args.output, args.new_rank)
    elif args.method == "ties":
        merger.merge_ties(
            loras, args.output,
            density=args.density,
            majority_sign=not args.no_majority_sign
        )
    
    print("\nMerge complete!")


if __name__ == "__main__":
    main()
