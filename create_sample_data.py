#!/usr/bin/env python3
"""
Sample Data Creation Script for Wheelchair Accessibility Detection
Creates sample data structure and example annotations for testing
"""

import os
import json
import csv
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random


def create_sample_images(output_dir: str, num_samples: int = 100):
    """
    Create sample images with different accessibility features
    
    Args:
        output_dir: Directory to save sample images
        num_samples: Number of sample images to create
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Define sample scenarios
    scenarios = [
        # (threshold, entrance, door, description)
        (0, 0, 0, "flat_manual"),      # No threshold, flat entrance, manual door
        (0, 0, 1, "flat_auto"),        # No threshold, flat entrance, automatic door
        (1, 1, 0, "low_ramp_manual"),  # Low threshold, ramp, manual door
        (1, 1, 1, "low_ramp_auto"),    # Low threshold, ramp, automatic door
        (2, 2, 0, "high_stairs_manual"), # High threshold, stairs, manual door
        (2, 2, 1, "high_stairs_auto"),   # High threshold, stairs, automatic door
        (0, 1, 0, "flat_ramp_manual"),  # No threshold, ramp, manual door
        (1, 0, 1, "low_flat_auto"),     # Low threshold, flat, automatic door
    ]
    
    annotations = []
    
    for i in range(num_samples):
        # Select random scenario
        threshold, entrance, door, desc = random.choice(scenarios)
        
        # Create image
        img = create_accessibility_image(threshold, entrance, door, desc)
        
        # Save image
        filename = f"sample_{i:03d}_{desc}.jpg"
        img_path = os.path.join(output_dir, filename)
        img.save(img_path, "JPEG", quality=95)
        
        # Add to annotations
        annotations.append({
            "file": filename,
            "threshold": threshold,
            "entrance": entrance,
            "door": door,
            "description": desc
        })
    
    return annotations


def create_accessibility_image(threshold: int, entrance: int, door: int, description: str):
    """
    Create a synthetic accessibility image
    
    Args:
        threshold: Threshold level (0=none, 1=low, 2=high)
        entrance: Entrance type (0=flat, 1=ramp, 2=stairs)
        door: Door type (0=manual, 1=automatic)
        description: Description of the scenario
        
    Returns:
        PIL Image
    """
    # Create base image
    width, height = 400, 300
    img = Image.new('RGB', (width, height), color=(135, 206, 235))  # Sky blue background
    
    draw = ImageDraw.Draw(img)
    
    # Draw ground
    ground_y = height - 80
    draw.rectangle([0, ground_y, width, height], fill=(139, 69, 19))  # Brown ground
    
    # Draw building
    building_x = 200
    building_width = 120
    building_height = 150
    draw.rectangle([building_x, ground_y - building_height, 
                   building_x + building_width, ground_y], 
                  fill=(220, 220, 220))  # Light gray building
    
    # Draw door
    door_width = 40
    door_height = 80
    door_x = building_x + (building_width - door_width) // 2
    door_y = ground_y - door_height
    
    if door == 1:  # Automatic door
        # Draw automatic door with sensor
        draw.rectangle([door_x, door_y, door_x + door_width, door_y + door_height], 
                      fill=(100, 100, 100))  # Dark gray automatic door
        # Draw sensor
        draw.ellipse([door_x + door_width - 10, door_y + 10, 
                     door_x + door_width - 5, door_y + 15], 
                    fill=(255, 0, 0))  # Red sensor
    else:  # Manual door
        # Draw manual door with handle
        draw.rectangle([door_x, door_y, door_x + door_width, door_y + door_height], 
                      fill=(139, 69, 19))  # Brown manual door
        # Draw handle
        draw.ellipse([door_x + door_width - 15, door_y + door_height // 2 - 5, 
                     door_x + door_width - 10, door_y + door_height // 2 + 5], 
                    fill=(255, 215, 0))  # Gold handle
    
    # Draw entrance based on type
    entrance_start_x = building_x - 50
    entrance_end_x = building_x + building_width + 50
    
    if entrance == 0:  # Flat entrance
        # Draw flat path
        draw.rectangle([entrance_start_x, ground_y - 5, entrance_end_x, ground_y], 
                      fill=(105, 105, 105))  # Dark gray flat path
    
    elif entrance == 1:  # Ramp
        # Draw ramp
        ramp_height = 20
        draw.polygon([(entrance_start_x, ground_y), 
                     (entrance_end_x, ground_y - ramp_height),
                     (entrance_end_x, ground_y),
                     (entrance_start_x, ground_y)], 
                    fill=(105, 105, 105))  # Dark gray ramp
        # Draw ramp lines
        for i in range(3):
            y = ground_y - (i + 1) * ramp_height // 3
            draw.line([(entrance_start_x, y), (entrance_end_x, y)], 
                     fill=(255, 255, 255), width=2)
    
    elif entrance == 2:  # Stairs
        # Draw stairs
        stair_width = 20
        num_stairs = 3
        for i in range(num_stairs):
            stair_x = entrance_start_x + i * stair_width
            stair_y = ground_y - (i + 1) * 8
            draw.rectangle([stair_x, stair_y, stair_x + stair_width, ground_y - i * 8], 
                          fill=(105, 105, 105))  # Dark gray stairs
    
    # Draw threshold based on level
    if threshold > 0:
        threshold_height = threshold * 8
        threshold_y = ground_y - threshold_height
        draw.rectangle([door_x - 5, threshold_y, door_x + door_width + 5, ground_y], 
                      fill=(160, 82, 45))  # Saddle brown threshold
        
        if threshold == 2:  # High threshold
            # Add warning sign
            draw.rectangle([door_x + door_width + 10, threshold_y - 20, 
                           door_x + door_width + 30, threshold_y], 
                          fill=(255, 0, 0))  # Red warning
            draw.text([door_x + door_width + 12, threshold_y - 15], "!", 
                     fill=(255, 255, 255))
    
    # Add title
    try:
        # Try to use default font
        font = ImageFont.load_default()
    except:
        font = None
    
    title_text = f"Threshold: {['None', 'Low', 'High'][threshold]}, "
    title_text += f"Entrance: {['Flat', 'Ramp', 'Stairs'][entrance]}, "
    title_text += f"Door: {['Manual', 'Automatic'][door]}"
    
    draw.text([10, 10], title_text, fill=(0, 0, 0), font=font)
    
    return img


def create_annotations_csv(annotations: list, output_path: str):
    """
    Create CSV file with annotations
    
    Args:
        annotations: List of annotation dictionaries
        output_path: Path to save CSV file
    """
    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['file', 'threshold', 'entrance', 'door', 'description']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for ann in annotations:
            writer.writerow(ann)


def create_annotations_json(annotations: list, output_path: str):
    """
    Create JSON file with annotations
    
    Args:
        annotations: List of annotation dictionaries
        output_path: Path to save JSON file
    """
    with open(output_path, 'w', encoding='utf-8') as jsonfile:
        json.dump(annotations, jsonfile, indent=2, ensure_ascii=False)


def split_annotations(annotations: list, train_ratio: float = 0.7, val_ratio: float = 0.2):
    """
    Split annotations into train, validation, and test sets
    
    Args:
        annotations: List of all annotations
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        
    Returns:
        Tuple of (train_annotations, val_annotations, test_annotations)
    """
    random.shuffle(annotations)
    
    total = len(annotations)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    
    train_ann = annotations[:train_size]
    val_ann = annotations[train_size:train_size + val_size]
    test_ann = annotations[train_size + val_size:]
    
    return train_ann, val_ann, test_ann


def main():
    parser = argparse.ArgumentParser(description='Create sample data for wheelchair accessibility detection')
    parser.add_argument('--output-dir', type=str, default='data',
                       help='Output directory for data')
    parser.add_argument('--num-samples', type=int, default=100,
                       help='Number of sample images to create')
    parser.add_argument('--train-ratio', type=float, default=0.7,
                       help='Ratio for training set')
    parser.add_argument('--val-ratio', type=float, default=0.2,
                       help='Ratio for validation set')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Create images directory
    images_dir = os.path.join(args.output_dir, 'images')
    
    print(f"Creating {args.num_samples} sample images...")
    annotations = create_sample_images(images_dir, args.num_samples)
    
    print("Splitting data into train/val/test sets...")
    train_ann, val_ann, test_ann = split_annotations(
        annotations, args.train_ratio, args.val_ratio
    )
    
    print(f"Train set: {len(train_ann)} samples")
    print(f"Validation set: {len(val_ann)} samples")
    print(f"Test set: {len(test_ann)} samples")
    
    # Save annotations
    print("Saving annotations...")
    
    # CSV format
    create_annotations_csv(train_ann, os.path.join(args.output_dir, 'train.csv'))
    create_annotations_csv(val_ann, os.path.join(args.output_dir, 'val.csv'))
    create_annotations_csv(test_ann, os.path.join(args.output_dir, 'test.csv'))
    
    # JSON format
    create_annotations_json(train_ann, os.path.join(args.output_dir, 'train.json'))
    create_annotations_json(val_ann, os.path.join(args.output_dir, 'val.json'))
    create_annotations_json(test_ann, os.path.join(args.output_dir, 'test.json'))
    
    # Create data summary
    summary = {
        'total_samples': len(annotations),
        'train_samples': len(train_ann),
        'val_samples': len(val_ann),
        'test_samples': len(test_ann),
        'class_distribution': {
            'threshold': {
                'none': sum(1 for ann in annotations if ann['threshold'] == 0),
                'low': sum(1 for ann in annotations if ann['threshold'] == 1),
                'high': sum(1 for ann in annotations if ann['threshold'] == 2)
            },
            'entrance': {
                'flat': sum(1 for ann in annotations if ann['entrance'] == 0),
                'ramp': sum(1 for ann in annotations if ann['entrance'] == 1),
                'stairs': sum(1 for ann in annotations if ann['entrance'] == 2)
            },
            'door': {
                'manual': sum(1 for ann in annotations if ann['door'] == 0),
                'automatic': sum(1 for ann in annotations if ann['door'] == 1)
            }
        }
    }
    
    with open(os.path.join(args.output_dir, 'data_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nSample data created successfully!")
    print(f"Images saved to: {images_dir}")
    print(f"Annotations saved to: {args.output_dir}")
    print(f"Data summary saved to: {os.path.join(args.output_dir, 'data_summary.json')}")
    
    print("\nClass Distribution:")
    print("Threshold:", summary['class_distribution']['threshold'])
    print("Entrance:", summary['class_distribution']['entrance'])
    print("Door:", summary['class_distribution']['door'])


if __name__ == "__main__":
    main()
