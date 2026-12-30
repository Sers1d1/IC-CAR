#!/usr/bin/env python3
"""
I-CoT Attention Visualization Script

Visualizes the three stages of Image Chain-of-Thought reasoning:
- Stage 1 (Spatial): "where" - spatial layout and object positions  
- Stage 2 (Contact): "how" - contact patterns between entities
- Stage 3 (Interaction): "what" - final interaction semantics

Usage:
    python visualize_i_cot_attention.py \
        --resume /path/to/checkpoint.pt \
        --dataset hico \
        --vis_dir ./i_cot_visualizations \
        --num_samples 10
"""

import argparse
import json
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader

# Local imports
import utils.misc as utils
from datasets import build_dataset
from models import build_model
from arguments import get_args_parser
from utils.visualizer import Visualizer
from clip import tokenize
from engine import evaluation_texts, prepare_text_inputs


def main(args):
    """Main visualization function"""
    
    device = torch.device(args.device)
    print(f"[INFO] Using device: {device}")
    
    # Load checkpoint first to get the correct args
    if args.resume:
        print(f"[INFO] Loading checkpoint from {args.resume}")
        checkpoint = utils.load_checkpoint(args.resume)
        # Use args from checkpoint if available
        if 'args' in checkpoint:
            checkpoint_args = checkpoint['args']
            print(f"[INFO] Checkpoint args keys: {list(vars(checkpoint_args).keys())[:10]}...")
            print(f"[INFO] Using args from checkpoint:")
            print(f"      image_resolution={getattr(checkpoint_args, 'image_resolution', 'N/A')}")
            print(f"      vision_patch_size={getattr(checkpoint_args, 'vision_patch_size', 'N/A')}")
            print(f"      hoi_token_length={getattr(checkpoint_args, 'hoi_token_length', 'N/A')}")
            print(f"      embed_dim={getattr(checkpoint_args, 'embed_dim', 'N/A')}")
            
            # Get default args to supplement ONLY missing keys
            default_parser = get_args_parser()
            default_args = default_parser.parse_args([])
            default_keys = set(vars(default_args).keys())
            checkpoint_keys = set(vars(checkpoint_args).keys())
            missing_keys = default_keys - checkpoint_keys
            
            print(f"[INFO] Missing keys in checkpoint: {missing_keys}")
            for key in missing_keys:
                setattr(checkpoint_args, key, getattr(default_args, key))
                print(f"      [supplemented] {key}={getattr(default_args, key)}")
            
            if args.car_anchor_bank:
                checkpoint_args.car_anchor_bank = args.car_anchor_bank
            checkpoint_args.num_samples = args.num_samples
            if args.vis_dir:
                checkpoint_args.vis_dir = args.vis_dir
            args = checkpoint_args
        else:
            print(f"[ERROR] No args saved in checkpoint, cannot proceed")
            return
    else:
        print("[ERROR] No checkpoint provided, cannot proceed")
        return
    
    # Build model with args from checkpoint
    print("[INFO] Loading model...")
    model, _, _ = build_model(args)
    model.to(device)
    model_without_ddp = model
    
    # Load checkpoint weights
    print("[INFO] Loading checkpoint weights...")
    try:
        model_without_ddp.load_state_dict(checkpoint['model'], strict=model.car is not None)
        print("[✓] Checkpoint weights loaded successfully")
    except RuntimeError as e:
        if model.car is not None:
            raise
        print(f"[WARNING] Some weights have shape mismatch, loading with best effort...")
        # Manually load state dict, skipping mismatched shapes
        state_dict = checkpoint['model']
        model_state = model_without_ddp.state_dict()
        loaded_keys = 0
        skipped_keys = 0
        
        for key, value in state_dict.items():
            if key in model_state:
                if value.shape == model_state[key].shape:
                    model_state[key] = value
                    loaded_keys += 1
                else:
                    print(f"[SKIP] {key}: shape mismatch {value.shape} vs {model_state[key].shape}")
                    skipped_keys += 1
        
        model_without_ddp.load_state_dict(model_state)
        print(f"[✓] Loaded {loaded_keys} weights, skipped {skipped_keys} mismatched weights")
    
    model.eval()
    print("[✓] Model loaded successfully")
    
    # Build dataset
    print("[INFO] Building validation dataset...")
    dataset_val = build_dataset(image_set='val', args=args)
    
    # **关键：用小 batch size 避免 CUDA bug**
    small_batch_size = min(2, args.batch_size)  # 最多 2
    print(f"[INFO] Using batch_size={small_batch_size} (reduced from {args.batch_size} to avoid CUDA bug)")
    
    loader_val = DataLoader(
        dataset_val, 
        batch_size=small_batch_size, 
        shuffle=False,
        collate_fn=utils.collate_fn,
        num_workers=0  # Use 0 to avoid multiprocessing issues in some environments
    )
    print(f"[✓] Dataset loaded: {len(dataset_val)} images")
    
    # Ensure vis_dir is set if not explicitly provided
    if not hasattr(args, 'vis_dir') or not args.vis_dir:
        # Use output_dir if available, otherwise use default i_cot_visualizations
        if args.output_dir:
            args.vis_dir = str(Path(args.output_dir) / 'i_cot_visualizations')
        else:
            args.vis_dir = './i_cot_visualizations'
    
    # Create visualizer
    visualizer = Visualizer(args)
    print(f"[✓] Visualizer initialized, output directory: {args.vis_dir}")
    
    # Visualization loop
    num_visualized = 0
    num_to_visualize = args.num_samples if hasattr(args, 'num_samples') and args.num_samples > 0 else 10
    
    print(f"\n[INFO] Starting visualization of {num_to_visualize} samples...")
    print("=" * 80)
    
    if model.car is not None:
        class_data = model.car.class_index
    else:
        with open(args.description_file_path, encoding="utf-8") as stream:
            class_data = json.load(stream)
    text, entries = prepare_text_inputs(model, evaluation_texts(dataset_val), device, class_data)
    class_inputs = {"car_indices": entries} if model.car is not None else {"hoi_descriptions_tree_emb": entries}
    with torch.no_grad():
        for batch_idx, batch_data in enumerate(loader_val):
            if num_visualized >= num_to_visualize:
                break
            images, targets = batch_data[:2]
            images = images.to(device)
            # Get image masks and sizes
            image_mask = images.mask
            # Get image sizes from targets, not from images object
            img_sizes = torch.stack([targets[z]['size'] for z in range(len(targets))], dim=0).to(device)
            
            outputs = model(images.tensors, text, image_mask, img_sizes,
                            return_i_cot_attn=True, **class_inputs)

            # Visualize I-CoT attention for each image in batch
            visualizer.visualize_i_cot_attention(
                images=images,  # Pass the full NestedTensor object
                targets=targets,
                outputs=outputs,
                vis_threshold=0.05  # Lower threshold to capture more detections
            )
            
            num_visualized += len(targets)
            print(f"  [✓] Visualized {len(targets)} images (total: {num_visualized})")
    
    print("\n" + "=" * 80)
    print(f"[✓] Visualization complete! Results saved to: {args.vis_dir}")
    print(f"    Generated {num_visualized} visualizations")
    print("\nVisualization includes:")
    print("  - 4-panel comparison: Original + Spatial + Contact + Interaction")
    print("  - Individual stage attention maps for top-5 predictions")
    print("  - Blue boxes = Person, Red boxes = Object")
    print("  - Heat maps show model attention (bright = high attention)")


if __name__ == '__main__':
    parser = get_args_parser()
    
    # Add visualization-specific arguments (only new ones not in arguments.py)
    parser.add_argument('--num_samples', type=int, default=10, 
                       help='Number of images to visualize (default: 10)')
    
    args = parser.parse_args()
    
    # Ensure evaluation mode
    args.eval = True
    
    # Create vis_dir if not specified
    if not args.vis_dir:
        args.vis_dir = './i_cot_visualizations'
    
    main(args)
