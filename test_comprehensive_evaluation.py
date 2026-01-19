#!/usr/bin/env python3
"""
Enhanced Brain Tumor Segmentation Evaluation Script

This script evaluates trained DenseNet models on brain tumor segmentation tasks.
Features class-specific threshold optimization for improved performance.

Key features:
- Evaluates on train/validation/test splits
- Class-specific threshold optimization (WT, TC, ET)
- Computes comprehensive metrics (Dice, IoU, Sensitivity, Specificity, AUC, Precision, Recall, F1)
- Saves detailed results in JSON and CSV formats
- No post-processing (CRF/morphological) - pure threshold-based evaluation

Usage:
    # Standard evaluation with fixed threshold
    python test_comprehensive_evaluation.py --model_path path/to/model.pth
    
    # With threshold optimization (recommended for better performance)
    python test_comprehensive_evaluation.py --model_path path/to/model.pth --optimize_threshold
    
    # Custom fixed threshold
    python test_comprehensive_evaluation.py --model_path path/to/model.pth --threshold 0.6
"""

import time
import os
import argparse
from glob import glob
import warnings
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from dataset import Dataset
from models.model import WithCFRModel
from metrics import compute_brain_tumor_metrics, aggregate_metrics, format_results_table
from sklearn.model_selection import train_test_split
import json
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import matplotlib.style as style
from matplotlib.patches import Patch
import cv2

# Hausdorff distance calculation removed



local_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

def parse_args():
    parser = argparse.ArgumentParser()

    # Basic Information
    parser.add_argument('--user', default='yk', type=str)
    parser.add_argument('--experiment', default='densenet_comprehensive_test', type=str)
    parser.add_argument('--date', default=local_time.split(' ')[0], type=str)

    # DataSet Information
    parser.add_argument('--root', default='path to training set', type=str)
    parser.add_argument('--img_paths_root', default='processed_data/trainImage', type=str)
    parser.add_argument('--mask_paths_root', default='processed_data/trainMask', type=str)
    parser.add_argument('--testImage_paths_root', default='processed_data/testImage', type=str)
    parser.add_argument('--testMask_paths_root', default='processed_data/testMask', type=str)
    parser.add_argument('--output_dir', default='comprehensive_results/', type=str)

    # Model path
    parser.add_argument('--model_path',
                        default='checkpoint_comprehensive_cfr\Bratsfinal2021/best_model.pth',
                        type=str)

    # Model specific parameters (matching training script)
    parser.add_argument('--growth_rate', default=24, type=int, help='DenseNet growth rate')
    parser.add_argument('--compression', default=0.5, type=float, help='DenseNet compression factor')
    parser.add_argument('--drop_rate', default=0.1, type=float, help='Dropout rate')
    parser.add_argument('--num_layers', default=[4, 4, 4, 4], type=list, help='Layers per dense block')
    parser.add_argument('--roi_height', default=160, type=int, help='ROI crop height')
    parser.add_argument('--roi_width', default=160, type=int, help='ROI crop width')

    parser.add_argument('--mode', default='comprehensive', type=str)
    parser.add_argument('--dataset', default='Dataset', type=str)
    parser.add_argument('--model_name', default='WithCFRModel', type=str)
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--seed', default=1000, type=int)
    parser.add_argument('-m', '--method', default='comprehensive', 
                        choices=['GetPicture', 'Calculate', 'comprehensive'],
                        help='GetPicture: save prediction images, Calculate: calculate from saved images, comprehensive: direct evaluation')
    
    # Evaluation options (inspired by unet_test.py but without post-processing)
    parser.add_argument('--optimize_threshold', action='store_true',
                        help='Find optimal threshold for each class using validation set')
    parser.add_argument('--threshold', default=0.5, type=float,
                        help='Fixed threshold for all classes (used if not optimizing)')
    parser.add_argument('--test_only', action='store_true',
                        help='Only evaluate on test set, skip training and validation evaluation')
    # Note: All metrics are calculated by default

    # Visualization saving
    parser.add_argument('--save_visuals', action='store_true',
                        help='Save side-by-side visualizations of image, ground truth, and prediction for each phase')
    parser.add_argument('--max_visuals_per_phase', default=100, type=int,
                        help='Maximum number of visualizations to save per phase')
    parser.add_argument('--save_channel_composite', action='store_true',
                        help='Save detailed channel-specific composite visualizations (T1, T1CE, T2, FLAIR)')
    parser.add_argument('--composite_samples', default=4, type=int,
                        help='Number of samples to generate for composite visualizations')

    args = parser.parse_args()
    return args

# Hausdorff distance calculation removed

# Boundary points function removed (no longer needed)

def dice_coefficient_manual(pred_mask, gt_mask):
    """
    Manually calculate Dice coefficient
    """
    pred_mask = (pred_mask > 0.5).astype(np.uint8)
    gt_mask = (gt_mask > 0.5).astype(np.uint8)
    
    intersection = np.sum(pred_mask * gt_mask)
    union = np.sum(pred_mask) + np.sum(gt_mask)
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    dice = (2.0 * intersection) / union
    return float(dice)

def sensitivity_manual(pred_mask, gt_mask):
    """
    Manually calculate Sensitivity (True Positive Rate)
    """
    pred_mask = (pred_mask > 0.5).astype(np.uint8)
    gt_mask = (gt_mask > 0.5).astype(np.uint8)
    
    tp = np.sum(pred_mask * gt_mask)  # True positives
    fn = np.sum(gt_mask * (1 - pred_mask))  # False negatives
    
    if (tp + fn) == 0:
        return 1.0  # No positive ground truth pixels
    
    sensitivity = tp / (tp + fn)
    return float(sensitivity)

def specificity_manual(pred_mask, gt_mask):
    """
    Manually calculate Specificity (True Negative Rate)
    """
    pred_mask = (pred_mask > 0.5).astype(np.uint8)
    gt_mask = (gt_mask > 0.5).astype(np.uint8)
    
    tn = np.sum((1 - pred_mask) * (1 - gt_mask))  # True negatives
    fp = np.sum(pred_mask * (1 - gt_mask))  # False positives
    
    if (tn + fp) == 0:
        return 1.0  # No negative ground truth pixels
    
    specificity = tn / (tn + fp)
    return float(specificity)

def compute_comprehensive_metrics_evaluation(output, target):
    """
    Compute comprehensive metrics matching the training script exactly
    Including AUC, precision, recall, F1, accuracy
    
    Args:
        output: Model predictions (batch_size, 3, H, W) for WT, TC, ET - logits or probabilities
        target: Ground truth (batch_size, 3, H, W) for WT, TC, ET
    
    Returns:
        Dictionary with comprehensive metrics for each label
    """
    with torch.no_grad():
        if torch.is_tensor(output):
            # Apply sigmoid to get probabilities for sklearn metrics
            probs = torch.sigmoid(output).cpu().numpy()
            output_np = output.cpu().numpy()
        else:
            # Assume already probabilities
            probs = output
            output_np = output
            
        if torch.is_tensor(target):
            target_np = target.cpu().numpy()
        else:
            target_np = target
    
        # Calculate metrics for each class
        metrics = {}
        labels = ['WT', 'TC', 'ET']
        # Initialize totals for averaging
        totals = {
            'dice': 0, 'sensitivity': 0, 'specificity': 0,
            'auc': 0, 'precision': 0, 'recall': 0, 'f1': 0
        }
    
        for i, label in enumerate(labels):
            # Collect metrics for each sample in batch
            dice_scores = []
            sens_scores = []
            spec_scores = []
            auc_scores = []
            precision_scores = []
            recall_scores = []
            f1_scores = []
            
            for j in range(probs.shape[0]):  # For each sample in batch
                # Raw logits for our custom metrics (dice, sensitivity, specificity)
                pred_logits = output_np[j, i:i+1, :, :]  # Keep dims for compatibility
                gt = target_np[j, i:i+1, :, :]
                
                # Probabilities and binary targets for sklearn metrics
                pred_probs = probs[j, i, :, :].flatten()
                pred_binary = (pred_probs > 0.5).astype(int)
                gt_binary = target_np[j, i, :, :].flatten().astype(int)
                
                # Our custom metrics (handle sigmoid internally)
                dice = dice_coefficient_manual(pred_probs.reshape(1, *pred_probs.shape), 
                                             gt_binary.reshape(1, *gt_binary.shape))
                sens = sensitivity_manual(pred_probs.reshape(1, *pred_probs.shape), 
                                        gt_binary.reshape(1, *gt_binary.shape))
                spec = specificity_manual(pred_probs.reshape(1, *pred_probs.shape), 
                                        gt_binary.reshape(1, *gt_binary.shape))
                
                # Sklearn metrics
                try:
                    from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
                    
                    # AUC-ROC
                    if len(np.unique(gt_binary)) > 1:  # Check if both classes are present
                        auc = roc_auc_score(gt_binary, pred_probs)
                    else:
                        auc = 0.5  # Default when only one class present
                    
                    # Precision, Recall, F1-score
                    precision = precision_score(gt_binary, pred_binary, zero_division=0)
                    recall = recall_score(gt_binary, pred_binary, zero_division=0)
                    f1 = f1_score(gt_binary, pred_binary, zero_division=0)
                    
                except Exception as e:
                    # Fallback values in case of any errors
                    auc = 0.0
                    precision = 0.0
                    recall = float(sens)  # Use our sensitivity as recall
                    f1 = 0.0
                
                # Collect scores
                dice_scores.append(dice)
                sens_scores.append(sens)
                spec_scores.append(spec)
                auc_scores.append(auc)
                precision_scores.append(precision)
                recall_scores.append(recall)
                f1_scores.append(f1)
            
            # Store as arrays for compatibility with aggregate_metrics
            metrics[label] = {
                'dice': np.array(dice_scores),
                'sensitivity': np.array(sens_scores),
                'specificity': np.array(spec_scores),
                'auc': np.array(auc_scores),
                'precision': np.array(precision_scores),
                'recall': np.array(recall_scores),
                'f1': np.array(f1_scores)
            }
            
            # Add to totals for averaging
            totals['dice'] += np.mean(dice_scores)
            totals['sensitivity'] += np.mean(sens_scores)
            totals['specificity'] += np.mean(spec_scores)
            totals['auc'] += np.mean(auc_scores)
            totals['precision'] += np.mean(precision_scores)
            totals['recall'] += np.mean(recall_scores)
            totals['f1'] += np.mean(f1_scores)
        
        # Average metrics across all classes
        avg_scores = {
            'dice': [],
            'sensitivity': [],
            'specificity': [],
            'auc': [],
            'precision': [],
            'recall': [],
            'f1': []
        }
        
        # Collect all scores for averaging
        for label in labels:
            for metric in avg_scores.keys():
                avg_scores[metric].extend(metrics[label][metric])
        
        metrics['average'] = {
            'dice': np.array(avg_scores['dice']),
            'sensitivity': np.array(avg_scores['sensitivity']),
            'specificity': np.array(avg_scores['specificity']),
            'auc': np.array(avg_scores['auc']),
            'precision': np.array(avg_scores['precision']),
            'recall': np.array(avg_scores['recall']),
            'f1': np.array(avg_scores['f1'])
            }
    
    return metrics

def compute_brain_tumor_metrics_manual(output, target):
    """
    Wrapper function for backward compatibility
    """
    return compute_comprehensive_metrics_evaluation(output, target)

def apply_threshold(prob_mask, threshold=0.5):
    """
    Apply thresholding to the predicted probability mask.
    prob_mask: (n_classes, H, W) - sigmoid probabilities for each class (WT, TC, ET)
    Returns: (n_classes, H, W) - thresholded binary masks for each class
    """
    # Apply threshold to each channel independently
    thresholded_mask = (prob_mask > threshold).astype(np.uint8)
    return thresholded_mask

def find_optimal_threshold(prob_masks, gt_masks, thresholds=np.arange(0.1, 0.9, 0.05)):
    """
    Find optimal threshold for each class by maximizing Dice score
    """
    best_thresholds = []
    best_dice_scores = []
    
    for class_idx in range(prob_masks.shape[1]):  # For each class (WT, TC, ET)
        best_dice = 0
        best_thresh = 0.5
        
        for thresh in thresholds:
            # Apply threshold
            pred_mask = (prob_masks[:, class_idx] > thresh).astype(np.uint8)
            gt_mask = gt_masks[:, class_idx].astype(np.uint8)
            
            # Calculate Dice score
            intersection = np.sum(pred_mask * gt_mask)
            union = np.sum(pred_mask) + np.sum(gt_mask)
            dice = (2 * intersection) / (union + 1e-8)
            
            if dice > best_dice:
                best_dice = dice
                best_thresh = thresh
        
        best_thresholds.append(best_thresh)
        best_dice_scores.append(best_dice)
    
    return best_thresholds, best_dice_scores

def optimize_thresholds(model, val_loader):
    """Find optimal thresholds for each class using validation set"""
    print("\n🔍 Optimizing thresholds using validation set...")
    model.eval()
    
    all_prob_masks = []
    all_gt_masks = []
    
    with torch.no_grad():
        for i, data in enumerate(tqdm(val_loader, desc="Collecting predictions")):
            input, target = data
            input = input.cuda()
            target = target.cuda()
            output = model(input)
            output_np = torch.sigmoid(output).cpu().numpy()
            target_np = target.cpu().numpy()
            
            all_prob_masks.append(output_np)
            all_gt_masks.append(target_np)
    
    # Concatenate all batches
    prob_masks = np.concatenate(all_prob_masks, axis=0)  # (N, C, H, W)
    gt_masks = np.concatenate(all_gt_masks, axis=0)      # (N, C, H, W)
    
    # Find optimal thresholds
    best_thresholds, best_dice_scores = find_optimal_threshold(prob_masks, gt_masks)
    
    print(f"Optimal thresholds found:")
    print(f"  WT (Class 0): {best_thresholds[0]:.3f} (Dice: {best_dice_scores[0]:.3f})")
    print(f"  TC (Class 1): {best_thresholds[1]:.3f} (Dice: {best_dice_scores[1]:.3f})")
    print(f"  ET (Class 2): {best_thresholds[2]:.3f} (Dice: {best_dice_scores[2]:.3f})")
    
    return best_thresholds

class VisualizationSaver:
    """Save grid-style visualizations of input image, GT, and prediction."""
    def __init__(self, base_output_dir, date_str, max_per_phase=100, grid_size=4):
        from datetime import datetime
        # Create a unique visualization root directory per run
        time_suffix = datetime.now().strftime('%Y%m%d-%H%M%S')
        self.root = os.path.join(base_output_dir, f"visualizations_{date_str}_{time_suffix}")
        os.makedirs(self.root, exist_ok=True)
        self.max_per_phase = max_per_phase
        self.saved_counts = {}
        self.grid_size = grid_size  # 4x4 grid
        self.accumulated_data = {}  # Store data until we have enough for a grid

    def _to_rgb_from_multi_channel(self, image_chw):
        """
        Convert a multi-channel CHW float32 image to uint8 HWC RGB for visualization.
        - If >=3 channels: take first 3 channels, min-max normalize each independently.
        - Else: average channels to grayscale and stack to 3 channels.
        """
        c, h, w = image_chw.shape
        img = image_chw
        if c >= 3:
            rgb = []
            for k in range(3):
                ch = img[k]
                ch_min, ch_max = float(ch.min()), float(ch.max())
                if ch_max > ch_min:
                    ch_norm = (ch - ch_min) / (ch_max - ch_min)
                else:
                    ch_norm = np.zeros_like(ch)
                rgb.append((ch_norm * 255.0).astype(np.uint8))
            rgb_img = np.stack(rgb, axis=-1)
        else:
            ch = img.mean(axis=0)
            ch_min, ch_max = float(ch.min()), float(ch.max())
            if ch_max > ch_min:
                ch_norm = (ch - ch_min) / (ch_max - ch_min)
            else:
                ch_norm = np.zeros_like(ch)
            g = (ch_norm * 255.0).astype(np.uint8)
            rgb_img = np.stack([g, g, g], axis=-1)
        return rgb_img

    def _create_overlay(self, input_rgb, gt_rgb, pred_rgb):
        """Create an overlay visualization showing input with GT and prediction overlays"""
        # Convert input to grayscale background
        input_gray = np.mean(input_rgb, axis=2, keepdims=True)
        input_gray = np.repeat(input_gray, 3, axis=2).astype(np.uint8)
        
        # Create overlay
        overlay = input_gray.copy()
        
        # Add GT in semi-transparent green/red/yellow
        gt_mask = np.any(gt_rgb > 0, axis=2)
        overlay[gt_mask] = overlay[gt_mask] * 0.6 + gt_rgb[gt_mask] * 0.4
        
        # Add prediction contours in white
        pred_mask = np.any(pred_rgb > 0, axis=2)
        # Create contour effect
        import cv2
        pred_gray = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2GRAY)
        contours, _ = cv2.findContours(pred_gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 255, 255), 2)
        
        return overlay.astype(np.uint8)

    def _add_text_label(self, image, text, font_scale=0.6, thickness=1):
        """Add text label to the top of an image"""
        import cv2
        labeled_img = image.copy()
        
        # Add black background bar for textw
        text_height = 25
        labeled_img = np.concatenate([
            np.zeros((text_height, image.shape[1], 3), dtype=np.uint8),
            labeled_img
        ], axis=0)
        
        # Add white text
        cv2.putText(labeled_img, text, (5, 18), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
        
        return labeled_img

    def _extract_mri_channels(self, input_chw):
        """Extract individual MRI sequence channels from multi-channel input"""
        mri_channels = []
        c, h, w = input_chw.shape
        
        # Extract up to 4 channels (T1, T1CE, T2, FLAIR)
        for i in range(min(4, c)):
            channel = input_chw[i]
            # Normalize channel to 0-255
            ch_min, ch_max = float(channel.min()), float(channel.max())
            if ch_max > ch_min:
                ch_norm = (channel - ch_min) / (ch_max - ch_min)
            else:
                ch_norm = np.zeros_like(channel)
            
            # Convert to RGB (grayscale)
            ch_rgb = (ch_norm * 255.0).astype(np.uint8)
            ch_rgb = np.stack([ch_rgb, ch_rgb, ch_rgb], axis=-1)
            mri_channels.append(ch_rgb)
        
        # Fill with black if less than 4 channels
        while len(mri_channels) < 4:
            mri_channels.append(np.zeros((h, w, 3), dtype=np.uint8))
            
        return mri_channels

    def _create_grid(self, samples_data, phase_name, grid_idx):
        """Create a 4x4 grid visualization showing MRI sequences"""
        from skimage.io import imsave
        
        # Take the first sample for the grid
        if not samples_data:
            return None
            
        sample = samples_data[0]
        
        # Extract MRI channels from the input
        mri_channels = self._extract_mri_channels(sample['input_raw'])  # Use raw input
        mri_sequences = ['T1', 'T1CE', 'T2', 'FLAIR']
        
        # Prepare grid
        rows = []
        
        # Row 1: MRI sequences
        input_row = []
        for i in range(4):
            img = self._add_text_label(mri_channels[i], mri_sequences[i])
            input_row.append(img)
        rows.append(np.concatenate(input_row, axis=1))
        
        # Row 2: Ground truth (same GT repeated 4 times with channel labels)
        gt_labels = ['GT T1', 'GT T1CE', 'GT T2', 'GT FLAIR']
        gt_row = []
        for i in range(4):
            img = self._add_text_label(sample['gt'], gt_labels[i])
            gt_row.append(img)
        rows.append(np.concatenate(gt_row, axis=1))
        
        # Row 3: Predictions (same prediction repeated 4 times with channel labels)
        pred_labels = ['Pred T1', 'Pred T1CE', 'Pred T2', 'Pred FLAIR']
        pred_row = []
        for i in range(4):
            img = self._add_text_label(sample['pred'], pred_labels[i])
            pred_row.append(img)
        rows.append(np.concatenate(pred_row, axis=1))
        
        # Row 4: Overlays on different MRI sequences
        overlay_row = []
        for i in range(4):
            overlay = self._create_overlay(mri_channels[i], sample['gt'], sample['pred'])
            img = self._add_text_label(overlay, f"{mri_sequences[i]} Overlay")
            overlay_row.append(img)
        rows.append(np.concatenate(overlay_row, axis=1))
        
        # Combine all rows
        grid = np.concatenate(rows, axis=0)
        
        # Save grid
        phase_dir = os.path.join(self.root, phase_name.lower())
        os.makedirs(phase_dir, exist_ok=True)
        filename = os.path.join(phase_dir, f"grid_{grid_idx:03d}.png")
        imsave(filename, grid)
        
        return filename

    def save_batch(self, phase_name, inputs_np, gt_np, pred_np, start_index=0):
        """Accumulate samples and save in grid format"""
        if phase_name not in self.accumulated_data:
            self.accumulated_data[phase_name] = []
        
        batch_size = inputs_np.shape[0]
        for b in range(batch_size):
            if len(self.accumulated_data[phase_name]) >= self.max_per_phase:
                break
                
            img_rgb = self._to_rgb_from_multi_channel(inputs_np[b])
            gt_rgb = create_rgb_image(gt_np[b])
            pred_rgb = create_rgb_image(pred_np[b])
            
            self.accumulated_data[phase_name].append({
                'input': img_rgb,
                'input_raw': inputs_np[b],  # Store raw multi-channel input
                'gt': gt_rgb,
                'pred': pred_rgb
            })
        
        # Save grid when we have one sample (since we show MRI sequences of single sample)
        samples = self.accumulated_data[phase_name]
        while len(samples) >= 1:  # Changed from grid_size to 1
            grid_samples = samples[:1]  # Take just one sample
            samples = samples[1:]
            
            grid_idx = self.saved_counts.get(phase_name, 0)
            self._create_grid(grid_samples, phase_name, grid_idx)
            self.saved_counts[phase_name] = grid_idx + 1
        
        self.accumulated_data[phase_name] = samples

    def finalize(self):
        """Save any remaining samples as partial grids"""
        for phase_name, samples in self.accumulated_data.items():
            if samples:
                grid_idx = self.saved_counts.get(phase_name, 0)
                self._create_grid(samples, phase_name, grid_idx)
                self.saved_counts[phase_name] = grid_idx + 1


def evaluate_model(model, dataloader, phase_name, thresholds=None, visualizer=None, args=None):
    """Evaluate model with optional class-specific thresholds"""
    model.eval()
    metrics_batches = []
    print(f"\nEvaluating {phase_name} phase...")
    
    # Use provided thresholds or default 0.5 for all classes
    if thresholds is None:
        thresholds = [0.5, 0.5, 0.5]
    
    print(f"Using thresholds: WT={thresholds[0]:.3f}, TC={thresholds[1]:.3f}, ET={thresholds[2]:.3f}")
    print("📏 Computing comprehensive metrics...")
    
    # Setup advanced visualization directories
    advanced_vis_dir = None
    if args and args.save_channel_composite:
        from datetime import datetime
        time_suffix = datetime.now().strftime('%Y%m%d-%H%M%S')
        advanced_vis_dir = os.path.join(args.output_dir, f"channel_visualizations_{args.date}_{time_suffix}", phase_name.lower())
        os.makedirs(advanced_vis_dir, exist_ok=True)
        print(f"🎨 Channel composite visualizations will be saved to: {advanced_vis_dir}")
    
    with torch.no_grad():
        running_index = 0
        for i, data in enumerate(tqdm(dataloader, desc=f"{phase_name} evaluation")):
            input, target = data
            input_cuda = input.cuda()
            target_cuda = target.cuda()
            output = model(input_cuda)
            
            # Get raw sigmoid outputs
            output_np = torch.sigmoid(output).cpu().numpy()  # (B, C, H, W)
            
            # Always use comprehensive metrics implementation
            if any(t != 0.5 for t in thresholds):
                # Apply class-specific thresholds first, then compute metrics
                batch_size = output_np.shape[0]
                n_classes = output_np.shape[1]
                processed_batch = np.zeros_like(output_np, dtype=np.float32)
                
                for b in range(batch_size):
                    for c in range(n_classes):
                        processed_batch[b, c] = (output_np[b, c] > thresholds[c]).astype(np.float32)
                
                batch_metrics = compute_brain_tumor_metrics_manual(processed_batch, target_cuda)
                binary_pred = processed_batch
            else:
                batch_metrics = compute_brain_tumor_metrics_manual(output_np, target_cuda)
                binary_pred = (output_np > 0.5).astype(np.float32)
            
            metrics_batches.append(batch_metrics)

            # Save visualizations if requested
            if visualizer is not None:
                inputs_np = input.cpu().numpy()  # (B, C, H, W)
                gt_np = target.cpu().numpy()     # (B, C, H, W)
                visualizer.save_batch(phase_name, inputs_np, gt_np, binary_pred, start_index=running_index)
            
            # Generate channel composite visualizations
            if advanced_vis_dir is not None and i < 10:  # Limit to first 10 batches
                try:
                    for sample_idx in range(min(args.composite_samples, input.shape[0])):
                        save_path = os.path.join(advanced_vis_dir, f"batch_{i:03d}_sample_{sample_idx}")
                        save_channel_composite(input, target_cuda, binary_pred, save_path, sample_idx)
                        
                except Exception as e:
                    print(f"Warning: Failed to generate channel visualizations for batch {i}: {e}")
                    
            running_index += input.shape[0]
    
    aggregated_metrics = aggregate_metrics(metrics_batches)
    return aggregated_metrics

def generate_prediction_images(model, dataloader, output_dir):
    """Generate and save prediction images"""
    from skimage.io import imsave
    
    model.eval()
    
    # Create output directories
    pred_dir = os.path.join(output_dir, "predictions")
    gt_dir = os.path.join(output_dir, "ground_truth")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    
    sample_count = 0
    
    with torch.no_grad():
        for i, data in enumerate(tqdm(dataloader, desc="Generating images")):
            input, target = data
            input = input.cuda()
            target = target.cpu().numpy()
            
            output = model(input)
            output = torch.sigmoid(output).data.cpu().numpy()
            
            # Save each sample in the batch
            for j in range(output.shape[0]):
                sample_name = f"sample_{sample_count:04d}.png"
                
                # Save prediction image
                pred_rgb = create_rgb_image(output[j])
                imsave(os.path.join(pred_dir, sample_name), pred_rgb)
                
                # Save ground truth image
                gt_rgb = create_rgb_image(target[j])
                imsave(os.path.join(gt_dir, sample_name), gt_rgb)
                
                sample_count += 1
    
    print(f"Generated {sample_count} image pairs")

def create_rgb_image(mask):
    """Create RGB image from 3-channel mask (WT, TC, ET)"""
    rgb_image = np.zeros([mask.shape[1], mask.shape[2], 3], dtype=np.uint8)
    
    for idx in range(mask.shape[1]):
        for idy in range(mask.shape[2]):
            # WT (Whole Tumor) - Yellow
            if mask[0, idx, idy] > 0.5:
                rgb_image[idx, idy, 0] = 255  # Red
                rgb_image[idx, idy, 1] = 255  # Green
                rgb_image[idx, idy, 2] = 0    # Blue
            # TC (Tumor Core) - Red
            if mask[1, idx, idy] > 0.5:
                rgb_image[idx, idy, 0] = 255  # Red
                rgb_image[idx, idy, 1] = 0    # Green
                rgb_image[idx, idy, 2] = 0    # Blue
            # ET (Enhancing Tumor) - Blue
            if mask[2, idx, idy] > 0.5:
                rgb_image[idx, idy, 0] = 0    # Red
                rgb_image[idx, idy, 1] = 0    # Green
                rgb_image[idx, idy, 2] = 255  # Blue
    
    return rgb_image

def save_channel_composite(input_tensor, gt_mask, pred_mask, save_path, sample_idx=0):
    """Create composite visualization showing different input channels for the same sample"""
    # input_tensor: (B, C, H, W) - 4 channels: T1, T1ce, T2, FLAIR
    # gt_mask, pred_mask: (B, H, W) or (B, 3, H, W)
    input_img = input_tensor.detach().cpu().numpy() if torch.is_tensor(input_tensor) else input_tensor
    gt_mask = gt_mask.detach().cpu().numpy() if torch.is_tensor(gt_mask) else gt_mask
    pred_mask = pred_mask.detach().cpu().numpy() if torch.is_tensor(pred_mask) else pred_mask
    
    # Channel names
    channel_names = ['T1', 'T1CE', 'T2', 'FLAIR']
    
    # Create figure with 4 rows: channels, GT, Prediction, Overlay
    fig, axs = plt.subplots(4, 4, figsize=(16, 16))
    
    # Row 1: Different input channels
    for ch in range(4):
        if ch < input_img.shape[1]:  # Check if channel exists
            channel_data = input_img[sample_idx, ch]
            # Normalize channel for display
            ch_min, ch_max = channel_data.min(), channel_data.max()
            if ch_max > ch_min:
                channel_data = (channel_data - ch_min) / (ch_max - ch_min)
            axs[0, ch].imshow(channel_data, cmap='gray')
        else:
            axs[0, ch].imshow(np.zeros((160, 160)), cmap='gray')
        axs[0, ch].set_title(f'{channel_names[ch]}', fontsize=12, pad=10)
        axs[0, ch].axis('off')
    
    # Row 2: Ground Truth for each channel
    if gt_mask.ndim == 4 and gt_mask.shape[1] == 3:
        gt_rgb = create_rgb_image(gt_mask[sample_idx])
        for ch in range(4):
            axs[1, ch].imshow(gt_rgb)
            axs[1, ch].set_title(f'GT {channel_names[ch]}', fontsize=12, pad=10)
            axs[1, ch].axis('off')
    else:
        for ch in range(4):
            if gt_mask.ndim == 3:
                axs[1, ch].imshow(gt_mask[sample_idx], cmap='gray')
            else:
                axs[1, ch].imshow(gt_mask[sample_idx, 0] if gt_mask.ndim == 4 else gt_mask, cmap='gray')
            axs[1, ch].set_title(f'GT {channel_names[ch]}', fontsize=12, pad=10)
            axs[1, ch].axis('off')
    
    # Row 3: Prediction for each channel
    if pred_mask.ndim == 4 and pred_mask.shape[1] == 3:
        pred_binary = (pred_mask[sample_idx] > 0.5).astype(np.float32)
        pred_rgb = create_rgb_image(pred_binary)
        for ch in range(4):
            axs[2, ch].imshow(pred_rgb)
            axs[2, ch].set_title(f'Pred {channel_names[ch]}', fontsize=12, pad=10)
            axs[2, ch].axis('off')
    else:
        pred_binary = (pred_mask[sample_idx] > 0.5).astype(np.float32) if pred_mask.ndim == 4 else (pred_mask > 0.5).astype(np.float32)
        for ch in range(4):
            if pred_mask.ndim == 4:
                axs[2, ch].imshow(pred_binary, cmap='gray')
            else:
                axs[2, ch].imshow(pred_binary, cmap='gray')
            axs[2, ch].set_title(f'Pred {channel_names[ch]}', fontsize=12, pad=10)
            axs[2, ch].axis('off')
    
    # Row 4: Overlay for each channel
    for ch in range(4):
        if ch < input_img.shape[1]:
            # Get channel data
            channel_data = input_img[sample_idx, ch]
            ch_min, ch_max = channel_data.min(), channel_data.max()
            if ch_max > ch_min:
                channel_data = (channel_data - ch_min) / (ch_max - ch_min)
            
            # Create overlay
            base_img = (channel_data * 255).astype(np.uint8)
            base_img = cv2.cvtColor(base_img, cv2.COLOR_GRAY2BGR)
            
            # Add GT overlay if available
            if gt_mask.ndim == 4 and gt_mask.shape[1] == 3:
                gt_rgb = create_rgb_image(gt_mask[sample_idx])
                gt_mask_any = np.any(gt_rgb > 0, axis=2)
                base_img[gt_mask_any] = base_img[gt_mask_any] * 0.6 + gt_rgb[gt_mask_any] * 0.4
            
            # Add prediction contours
            if pred_mask.ndim == 4 and pred_mask.shape[1] == 3:
                pred_binary = (pred_mask[sample_idx] > 0.5).astype(np.uint8)
                pred_rgb = create_rgb_image(pred_binary)
                pred_gray = cv2.cvtColor(pred_rgb, cv2.COLOR_RGB2GRAY)
                contours, _ = cv2.findContours(pred_gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(base_img, contours, -1, (255, 255, 255), 2)
            
            axs[3, ch].imshow(base_img)
        else:
            axs[3, ch].imshow(np.zeros((160, 160, 3)), cmap='gray')
        axs[3, ch].set_title(f'{channel_names[ch]} Overlay', fontsize=12, pad=10)
        axs[3, ch].axis('off')
    
    # Add legend at the bottom
    legend_elements = [
        Patch(facecolor='yellow', label='WT (Whole Tumor)'),
        Patch(facecolor='red', label='TC (Tumor Core)'),
        Patch(facecolor='blue', label='ET (Enhancing Tumor)')
    ]
    fig.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(0.5, 0.02), 
              ncol=3, fontsize=10, frameon=True, fancybox=True, shadow=True)
    
    # Adjust layout
    plt.subplots_adjust(top=0.95, bottom=0.08, left=0.05, right=0.95, wspace=0.3, hspace=0.4)
    plt.savefig(f'{save_path}_channels_{sample_idx}.png', dpi=300, bbox_inches='tight')
    plt.close()


def calculate_from_images(output_dir):
    """Calculate metrics from saved images using raw predictions"""
    from skimage.io import imread
    pred_dir = os.path.join(output_dir, "predictions")
    gt_dir = os.path.join(output_dir, "ground_truth")
    pred_files = sorted(glob(os.path.join(pred_dir, "*.png")))
    gt_files = sorted(glob(os.path.join(gt_dir, "*.png")))
    if not pred_files or not gt_files:
        print("⚠️  No prediction or ground truth images found!")
        print("⚠️  Run with -m GetPicture first to generate images")
        return {}, {}, {}
    print(f"Found {len(pred_files)} prediction images")
    print(f"Found {len(gt_files)} ground truth images")
    all_metrics = []
    for pred_file, gt_file in zip(tqdm(pred_files), gt_files):
        pred_img = imread(pred_file)
        gt_img = imread(gt_file)
        pred_mask = rgb_to_mask(pred_img)
        gt_mask = rgb_to_mask(gt_img)
        
        # Use raw predictions (consistent with training)
        sample_metrics = compute_brain_tumor_metrics(pred_mask, gt_mask)
        all_metrics.append(sample_metrics)
    aggregated_metrics = aggregate_metrics(all_metrics)
    return {}, {}, aggregated_metrics

def rgb_to_mask(rgb_image):
    """Convert RGB image back to 3-channel mask"""
    mask = np.zeros([3, rgb_image.shape[0], rgb_image.shape[1]], dtype=np.float32)
    
    for idx in range(rgb_image.shape[0]):
        for idy in range(rgb_image.shape[1]):
            # WT (Yellow)
            if rgb_image[idx, idy, 0] == 255 and rgb_image[idx, idy, 1] == 255 and rgb_image[idx, idy, 2] == 0:
                mask[0, idx, idy] = 1.0
            # TC (Red)
            if rgb_image[idx, idy, 0] == 255 and rgb_image[idx, idy, 1] == 0 and rgb_image[idx, idy, 2] == 0:
                mask[1, idx, idy] = 1.0
            # ET (Blue)
            if rgb_image[idx, idy, 0] == 0 and rgb_image[idx, idy, 1] == 0 and rgb_image[idx, idy, 2] == 255:
                mask[2, idx, idy] = 1.0
    
    return mask

def main():
    args = parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print('Config -----')
    for arg in vars(args):
        print('%s: %s' %(arg, getattr(args, arg)))
    print('------------')

    # Create model
    print(f"=> Creating model {args.model_name}")
    model = WithCFRModel(
        growth_rate=args.growth_rate,
        num_layers_per_block=args.num_layers,
        compression=args.compression,
        drop_rate=args.drop_rate
    )
    
    model = model.cuda()
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")

    # Load checkpoint
    comprehensive_history = None
    if os.path.exists(args.model_path):
        print(f"=> Loading checkpoint {args.model_path}")
        checkpoint = torch.load(args.model_path, weights_only=False)
        
        if 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'], strict=False)
            print(f"=> Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
            
            # Extract comprehensive history from training
            if 'training_history' in checkpoint:
                comprehensive_history = checkpoint['training_history']
                print("=> Found comprehensive training history")
        else:
            model.load_state_dict(checkpoint, strict=False)
            print("=> Loaded checkpoint (no training history)")
    else:
        print(f"⚠️  Checkpoint not found: {args.model_path}")
        print("⚠️  Using untrained model for evaluation")
    
    model.eval()

    # Setup data
    print("\n=> Setting up datasets...")
    
    # Training data (for comprehensive evaluation)
    train_img_paths = sorted(glob(os.path.join(args.img_paths_root, '*.npy')))
    train_mask_paths = sorted(glob(os.path.join(args.mask_paths_root, '*.npy')))
    
    # Test data
    test_img_paths = sorted(glob(os.path.join(args.testImage_paths_root, '*.npy')))
    test_mask_paths = sorted(glob(os.path.join(args.testMask_paths_root, '*.npy')))
    
    # If no separate test set, use a subset of training data
    if not test_img_paths or not test_mask_paths:
        print("⚠️  No separate test set found, using train/val split")
        train_img_paths, test_img_paths, train_mask_paths, test_mask_paths = train_test_split(
            train_img_paths, train_mask_paths, test_size=0.2, random_state=args.seed
        )
    
    # Create train/val split from training data
    train_img_paths, val_img_paths, train_mask_paths, val_mask_paths = train_test_split(
        train_img_paths, train_mask_paths, test_size=0.2, random_state=args.seed
    )
    
    # Create datasets
    train_dataset = Dataset(args, train_img_paths, train_mask_paths, aug=False)  # No augmentation for evaluation
    val_dataset = Dataset(args, val_img_paths, val_mask_paths, aug=False)
    test_dataset = Dataset(args, test_img_paths, test_mask_paths, aug=False)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, 
                            num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                          num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, 
                           num_workers=args.num_workers, pin_memory=True)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"ROI size: {args.roi_height}x{args.roi_width}")

    # Choose evaluation method
    if args.method == "GetPicture":
        print("\n" + "="*60)
        print("GENERATING PREDICTION IMAGES")
        print("="*60)
        generate_prediction_images(model, test_loader, args.output_dir)
        print("✅ Prediction images generated!")
        print(f"📁 Images saved in: {args.output_dir}")
        print("\n💡 Next step: Run with -m Calculate to compute metrics")
        return
    
    elif args.method == "Calculate":
        print("\n" + "="*60)
        print("CALCULATING METRICS FROM SAVED IMAGES")
        print("="*60)
        train_metrics, val_metrics, test_metrics = calculate_from_images(args.output_dir)
        
    else:  # comprehensive mode
        print("\n" + "="*60)
        print("COMPREHENSIVE EVALUATION (Enhanced with Threshold Optimization)")
        print("="*60)
        
        # Optimize thresholds if requested
        thresholds = [args.threshold] * 3  # Default: same threshold for all classes
        if args.optimize_threshold and not args.test_only:
            print("\n🔍 Optimizing thresholds...")
            thresholds = optimize_thresholds(model, val_loader)
            print(f"Using optimized thresholds: {thresholds}")
        else:
            print(f"Using fixed threshold: {args.threshold} for all classes")
        
        # Optional visualizer
        visualizer = None
        if args.save_visuals:
            visualizer = VisualizationSaver(args.output_dir, args.date, args.max_visuals_per_phase)
            print(f"🖼️  Saving visualizations under: {visualizer.root}")

        # Initialize metrics
        train_metrics = {}
        val_metrics = {}
        
        if args.test_only:
            print("\n🎯 Running TEST-ONLY evaluation...")
            # Test evaluation only
            test_metrics = evaluate_model(model, test_loader, "Test", thresholds=thresholds, visualizer=visualizer, args=args)
        else:
            # Training evaluation
            train_metrics = evaluate_model(model, train_loader, "Training", thresholds=thresholds, visualizer=visualizer, args=args)
            
            # Validation evaluation
            val_metrics = evaluate_model(model, val_loader, "Validation", thresholds=thresholds, visualizer=visualizer, args=args)
            
            # Test evaluation
            test_metrics = evaluate_model(model, test_loader, "Test", thresholds=thresholds, visualizer=visualizer, args=args)
        
        # Finalize visualizations (save any remaining partial grids)
        if visualizer is not None:
            visualizer.finalize()
            print(f"✅ Visualizations saved to: {visualizer.root}")
    
    # Display comprehensive results table
    threshold_info = f"Optimized Thresholds: {[f'{t:.3f}' for t in thresholds]}" if args.optimize_threshold else f"Fixed Threshold: {args.threshold}"
    print("\n" + "="*80)
    if args.test_only:
        print(f"TEST-ONLY EVALUATION RESULTS ({threshold_info})")
    else:
        print(f"COMPREHENSIVE EVALUATION RESULTS ({threshold_info})")
    print("="*80)
    
    # Use comprehensive table formatting similar to training script
    total_params = sum(p.numel() for p in model.parameters())
    if args.test_only:
        format_test_only_evaluation_table(test_metrics, total_params, thresholds)
    else:
        format_comprehensive_evaluation_table(train_metrics, val_metrics, test_metrics, total_params, thresholds)
    
    # Also show the traditional table format
    print("\n" + "="*80)
    print("TRADITIONAL RESULTS TABLE")
    print("="*80)
    try:
        if args.test_only:
            format_results_table_test_only(test_metrics)
        else:
            format_results_table_comprehensive(train_metrics, val_metrics, test_metrics)
    except NameError:
        # Fallback to imported formatter
        if args.test_only:
            # Create dummy empty metrics for compatibility
            empty_metrics = {}
            format_results_table(empty_metrics, empty_metrics, test_metrics)
        else:
            format_results_table(train_metrics, val_metrics, test_metrics)
    
    # Save detailed results
    detailed_results = {
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        'test_metrics': test_metrics,
        'evaluation_info': {
            'model_path': args.model_path,
            'experiment': args.experiment,
            'date': args.date,
            'train_samples': len(train_dataset),
            'val_samples': len(val_dataset),
            'test_samples': len(test_dataset),
            'threshold_optimization': args.optimize_threshold,
            'thresholds': {
                'WT': thresholds[0] if 'thresholds' in locals() else args.threshold,
                'TC': thresholds[1] if 'thresholds' in locals() else args.threshold,
                'ET': thresholds[2] if 'thresholds' in locals() else args.threshold
            }
        }
    }
    
    # Save comprehensive results
    results_file = os.path.join(args.output_dir, f'comprehensive_results_{args.date}.json')
    with open(results_file, 'w') as f:
        json.dump(detailed_results, f, indent=2, default=str)
    
    print(f"✅ Detailed results saved to: {results_file}")
    
    # Create comprehensive evaluation plots
    plots_dir = os.path.join(args.output_dir, 'evaluation_plots')
    print("\n📊 Creating comprehensive evaluation plots...")
    try:
        create_evaluation_plots(train_metrics, val_metrics, test_metrics, plots_dir)
        print(f"✅ Evaluation plots successfully saved to: {plots_dir}")
    except Exception as e:
        print(f"⚠️  Could not create evaluation plots: {e}")
    
    # Create CSV summary
    csv_file = os.path.join(args.output_dir, f'results_summary_{args.date}.csv')
    create_csv_summary(train_metrics, val_metrics, test_metrics, csv_file)
    print(f"✅ CSV summary saved to: {csv_file}")
    
    # If we have training history, combine with current results
    if comprehensive_history:
        print("\n📊 Training history available - creating combined analysis...")
        
        # Get final training metrics from history if available
        if 'detailed_metrics' in comprehensive_history and comprehensive_history['detailed_metrics']:
            print("\n" + "="*80)
            print("TRAINING HISTORY vs FINAL EVALUATION")
            print("="*80)
            print("Training history contains detailed metrics from training phase.")
            print("Current evaluation provides comprehensive test results.")
            print("="*80)
    
    print("\n🎉 Comprehensive evaluation completed!")
    print(f"📁 Results saved in: {args.output_dir}")

def format_test_only_evaluation_table(test_metrics, total_params, thresholds):
    """Format test-only evaluation results into a comprehensive table"""
    
    print("\n" + "="*120)
    print("TEST-ONLY EVALUATION RESULTS")
    print("="*120)
    
    # Test-only evaluation table
    print(f"{'Metric':<15} {'Test Mean':<12} {'Test Std':<12} {'Performance':<15}")
    print("-"*120)
    
    # Comprehensive metrics comparison
    comprehensive_metrics = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'recall', 'f1']
    metric_names = ['Dice', 'Sensitivity', 'Specificity', 'AUC', 'Precision', 'Recall', 'F1']
    
    labels = ['WT', 'TC', 'ET']
    
    for label in labels:
        print(f"\n{label} (Class-specific Results):")
        print("-" * 60)
        
        for metric, metric_name in zip(comprehensive_metrics, metric_names):
            test_val = test_metrics.get(label, {}).get(metric, {'mean': 0, 'std': 0})
            
            # Performance assessment
            if test_val['mean'] >= 0.8:
                performance = "Excellent"
            elif test_val['mean'] >= 0.7:
                performance = "Good"
            elif test_val['mean'] >= 0.6:
                performance = "Fair"
            else:
                performance = "Poor"
            
            print(f"{metric_name:<15} {test_val['mean']:<12.3f} {test_val['std']:<12.3f} {performance:<15}")
    
    print("\n" + "="*120)
    print("MODEL AND EVALUATION INFORMATION")
    print("="*120)
    print(f"{'Model Info':<20} {'Value':<40} {'Details':<40}")
    print("-"*100)
    print(f"{'Architecture':<20} {'WithCFRModel (Comprehensive)':<40} {'DenseNet + CFR + AFENet':<40}")
    print(f"{'Total Parameters':<20} {f'{total_params:,}':<40} {'Comprehensive CFR blocks':<40}")
    print(f"{'Thresholds Used':<20} {f'WT:{thresholds[0]:.3f}, TC:{thresholds[1]:.3f}, ET:{thresholds[2]:.3f}':<40} {'Class-specific optimization':<40}")
    print(f"{'Evaluation Phase':<20} {'Test Only':<40} {'Focused test evaluation':<40}")
    print("="*120)

def format_comprehensive_evaluation_table(train_metrics, val_metrics, test_metrics, total_params, thresholds):
    """Format evaluation results into a comprehensive table similar to training script"""
    
    print("\n" + "="*160)
    print("COMPREHENSIVE CFR MODEL EVALUATION RESULTS - TRAINING & VALIDATION & TEST")
    print("="*160)
    
    # Combined evaluation table with all metrics
    print(f"{'Metric':<15} {'Train Mean':<12} {'Train Std':<12} {'Val Mean':<12} {'Val Std':<12} {'Test Mean':<12} {'Test Std':<12} {'Best Phase':<12}")
    print("-"*160)
    
    # Comprehensive metrics comparison
    comprehensive_metrics = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'recall', 'f1']
    metric_names = ['Dice', 'Sensitivity', 'Specificity', 'AUC', 'Precision', 'Recall', 'F1']
    
    labels = ['WT', 'TC', 'ET']
    
    for label in labels:
        print(f"\n{label} (Class-specific Results):")
        print("-" * 80)
        
        for metric, metric_name in zip(comprehensive_metrics, metric_names):
            train_val = train_metrics.get(label, {}).get(metric, {'mean': 0, 'std': 0})
            val_val = val_metrics.get(label, {}).get(metric, {'mean': 0, 'std': 0})
            test_val = test_metrics.get(label, {}).get(metric, {'mean': 0, 'std': 0})
            
            # Determine best performing phase (all metrics are higher is better)
            best_val = max(train_val['mean'], val_val['mean'], test_val['mean'])
            if best_val == train_val['mean']:
                best_phase = "Train"
            elif best_val == val_val['mean']:
                best_phase = "Val"
            else:
                best_phase = "Test"
            
            print(f"{metric_name:<15} {train_val['mean']:<12.3f} {train_val['std']:<12.3f} "
                  f"{val_val['mean']:<12.3f} {val_val['std']:<12.3f} "
                  f"{test_val['mean']:<12.3f} {test_val['std']:<12.3f} {best_phase:<12}")
    
    print("\n" + "="*160)
    print("MODEL AND EVALUATION INFORMATION")
    print("="*160)
    print(f"{'Model Info':<20} {'Value':<40} {'Details':<40}")
    print("-"*100)
    print(f"{'Architecture':<20} {'WithCFRModel (Comprehensive)':<40} {'DenseNet + CFR + AFENet':<40}")
    print(f"{'Total Parameters':<20} {f'{total_params:,}':<40} {'Comprehensive CFR blocks':<40}")
    print(f"{'Thresholds Used':<20} {f'WT:{thresholds[0]:.3f}, TC:{thresholds[1]:.3f}, ET:{thresholds[2]:.3f}':<40} {'Class-specific optimization':<40}")
    print(f"{'Evaluation Phases':<20} {'Train + Validation + Test':<40} {'Complete evaluation pipeline':<40}")
    print("="*160)

def create_evaluation_plots(train_metrics, val_metrics, test_metrics, save_dir):
    """Create comprehensive evaluation plots similar to training script"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    os.makedirs(save_dir, exist_ok=True)
    
    # Set up plotting style
    plt.rcParams['figure.figsize'] = (20, 15)
    plt.rcParams['font.size'] = 10
    
    labels = ['WT', 'TC', 'ET']
    metrics = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'recall', 'f1']
    metric_titles = ['Dice Coefficient', 'Sensitivity', 'Specificity', 'AUC-ROC', 'Precision', 'Recall', 'F1-Score']
    phases = ['Training', 'Validation', 'Test']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    # Create comprehensive comparison plots (2x4 grid for 7 metrics)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('Comprehensive CFR Model - Evaluation Results Comparison', fontsize=16, fontweight='bold')
    
    for idx, (metric, title) in enumerate(zip(metrics, metric_titles)):
        row = idx // 4
        col = idx % 4
        ax = axes[row, col]
        
        # Prepare data for plotting
        x_pos = np.arange(len(labels))
        width = 0.25
        
        train_means = [train_metrics.get(label, {}).get(metric, {'mean': 0})['mean'] for label in labels]
        val_means = [val_metrics.get(label, {}).get(metric, {'mean': 0})['mean'] for label in labels]
        test_means = [test_metrics.get(label, {}).get(metric, {'mean': 0})['mean'] for label in labels]
        
        train_stds = [train_metrics.get(label, {}).get(metric, {'std': 0})['std'] for label in labels]
        val_stds = [val_metrics.get(label, {}).get(metric, {'std': 0})['std'] for label in labels]
        test_stds = [test_metrics.get(label, {}).get(metric, {'std': 0})['std'] for label in labels]
        
        # Create bar plots
        bars1 = ax.bar(x_pos - width, train_means, width, yerr=train_stds, 
                      label='Training', color=colors[0], alpha=0.8, capsize=5)
        bars2 = ax.bar(x_pos, val_means, width, yerr=val_stds, 
                      label='Validation', color=colors[1], alpha=0.8, capsize=5)
        bars3 = ax.bar(x_pos + width, test_means, width, yerr=test_stds, 
                      label='Test', color=colors[2], alpha=0.8, capsize=5)
        
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Tumor Classes')
        ax.set_ylabel(title)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        def add_value_labels(bars, values):
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontsize=8)
        
        add_value_labels(bars1, train_means)
        add_value_labels(bars2, val_means)
        add_value_labels(bars3, test_means)
    
    # No empty subplots with 2x4 grid
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'comprehensive_evaluation_comparison.png'), dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(save_dir, 'comprehensive_evaluation_comparison.pdf'), bbox_inches='tight')
    plt.close()
    
    # Create individual class performance plots
    create_class_performance_plots(train_metrics, val_metrics, test_metrics, save_dir)
    
    print(f"📊 Comprehensive evaluation plots saved to: {save_dir}")

def create_class_performance_plots(train_metrics, val_metrics, test_metrics, save_dir):
    """Create individual plots for each class performance"""
    labels = ['WT', 'TC', 'ET']
    class_names = ['Whole Tumor', 'Tumor Core', 'Enhancing Tumor']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    metrics_info = [
        ('dice', 'Dice Coefficient'),
        ('sensitivity', 'Sensitivity'),
        ('specificity', 'Specificity'),
        ('auc', 'AUC-ROC'),
        ('precision', 'Precision'),
        ('recall', 'Recall'),
        ('f1', 'F1-Score')
    ]
    
    for label, class_name, color in zip(labels, class_names, colors):
        fig, axes = plt.subplots(2, 4, figsize=(18, 10))
        fig.suptitle(f'{class_name} ({label}) - Comprehensive Evaluation Results', fontsize=14, fontweight='bold')
        
        for idx, (metric, metric_name) in enumerate(metrics_info):
            row = idx // 4
            col = idx % 4
            ax = axes[row, col]
            
            # Get values for this class and metric
            train_val = train_metrics.get(label, {}).get(metric, {'mean': 0, 'std': 0})
            val_val = val_metrics.get(label, {}).get(metric, {'mean': 0, 'std': 0})
            test_val = test_metrics.get(label, {}).get(metric, {'mean': 0, 'std': 0})
            
            phases = ['Training', 'Validation', 'Test']
            means = [train_val['mean'], val_val['mean'], test_val['mean']]
            stds = [train_val['std'], val_val['std'], test_val['std']]
            
            # Create bar plot
            bars = ax.bar(phases, means, yerr=stds, color=[color]*3, alpha=0.7, capsize=5)
            
            # Add value labels
            for bar, mean, std in zip(bars, means, stds):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{mean:.3f}±{std:.3f}', ha='center', va='bottom', fontsize=9)
            
            ax.set_title(f'{metric_name}', fontweight='bold')
            ax.set_ylabel(metric_name)
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add performance reference lines for all metrics
            ax.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, label='Excellent (≥0.8)')
            ax.axhline(y=0.7, color='orange', linestyle='--', alpha=0.5, label='Good (≥0.7)')
            ax.legend()
        
        # No empty subplots with 2x4 grid
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{label.lower()}_evaluation_detailed.png'), dpi=300, bbox_inches='tight')
        plt.close()

def create_csv_summary(train_metrics, val_metrics, test_metrics, csv_file):
    """Create a CSV summary of results"""
    import csv
    
    with open(csv_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        # Header
        writer.writerow(['Label', 'Metric', 'Training_Mean', 'Training_Std', 
                        'Validation_Mean', 'Validation_Std', 'Test_Mean', 'Test_Std'])
        
        # Data rows (including all comprehensive metrics)
        labels = ['WT', 'TC', 'ET']
        metrics = ['dice', 'sensitivity', 'specificity', 'auc', 'precision', 'recall', 'f1']
        
        for label in labels:
            for metric in metrics:
                train_val = train_metrics.get(label, {}).get(metric, {'mean': 0, 'std': 0})
                val_val = val_metrics.get(label, {}).get(metric, {'mean': 0, 'std': 0})
                test_val = test_metrics.get(label, {}).get(metric, {'mean': 0, 'std': 0})
                
                writer.writerow([
                    label, metric,
                    f"{train_val['mean']:.4f}", f"{train_val['std']:.4f}",
                    f"{val_val['mean']:.4f}", f"{val_val['std']:.4f}",
                    f"{test_val['mean']:.4f}", f"{test_val['std']:.4f}"
                ])

# Local table formatter for test-only results
def format_results_table_test_only(test_metrics):
    def format_value(v):
        try:
            return f"{v['mean']:.3f} ± {v['std']:.3f}"
        except Exception:
            return "0.000 ± 0.000"

    print("\n" + "="*60)
    print("TEST-ONLY BRAIN TUMOR SEGMENTATION RESULTS")
    print("="*60)
    print(f"{'Label':<5} {'Metric':<8} {'Test Results':<15}")
    print(f"{'':5} {'':8} {'(Mean ± SD)':<15}")
    print("-"*60)

    labels = ['WT', 'TC', 'ET']
    rows = [
        ('dice', 'Dice'),
        ('sensitivity', 'Sen'),
        ('specificity', 'Spec'),
        ('auc', 'AUC'),
        ('precision', 'Prec'),
        ('recall', 'Recall'),
        ('f1', 'F1'),
    ]

    for label in labels:
        for idx, (metric_key, metric_name) in enumerate(rows):
            test_val = test_metrics.get(label, {}).get(metric_key, {'mean': 0.0, 'std': 0.0})

            label_str = label if idx == 0 else ""
            print(
                f"{label_str:<5} {metric_name:<8} "
                f"{format_value(test_val):<15}"
            )

    print("="*60)
    print("")

# Local table formatter for comprehensive results
def format_results_table_comprehensive(train_metrics, val_metrics, test_metrics):
    def format_value(v):
        try:
            return f"{v['mean']:.3f} ± {v['std']:.3f}"
        except Exception:
            return "0.000 ± 0.000"

    print("\n" + "="*100)
    print("COMPREHENSIVE BRAIN TUMOR SEGMENTATION RESULTS")
    print("="*100)
    print(f"{'Label':<5} {'Metric':<8} {'Training Results':<18} {'Validation Results':<20} {'Test Results':<15}")
    print(f"{'':5} {'':8} {'(Mean ± SD)':<18} {'(Mean ± SD)':<20} {'(Mean ± SD)':<15}")
    print("-"*100)

    labels = ['WT', 'TC', 'ET']
    rows = [
        ('dice', 'Dice'),
        ('sensitivity', 'Sen'),
        ('specificity', 'Spec'),
        ('auc', 'AUC'),
        ('precision', 'Prec'),
        ('recall', 'Recall'),
        ('f1', 'F1'),
    ]

    for label in labels:
        for idx, (metric_key, metric_name) in enumerate(rows):
            train_val = train_metrics.get(label, {}).get(metric_key, {'mean': 0.0, 'std': 0.0})
            val_val = val_metrics.get(label, {}).get(metric_key, {'mean': 0.0, 'std': 0.0})
            test_val = test_metrics.get(label, {}).get(metric_key, {'mean': 0.0, 'std': 0.0})

            label_str = label if idx == 0 else ""
            print(
                f"{label_str:<5} {metric_name:<8} "
                f"{format_value(train_val):<18} {format_value(val_val):<20} {format_value(test_val):<15}"
            )

    print("="*100)
    print("")

if __name__ == '__main__':
    main() 