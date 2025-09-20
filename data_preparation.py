#!/usr/bin/env python3
"""
Data Preparation Script for Wheelchair Accessibility Detection
Utilities for preparing and organizing real-world accessibility data
"""

import os
import json
import csv
import argparse
from pathlib import Path
import shutil
from typing import List, Dict, Tuple
import pandas as pd
from PIL import Image
import requests
from urllib.parse import urlparse
import hashlib


class AccessibilityDataProcessor:
    """
    Data processor for accessibility detection dataset
    """
    
    def __init__(self, output_dir: str):
        """
        Initialize data processor
        
        Args:
            output_dir: Output directory for processed data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.output_dir / 'images').mkdir(exist_ok=True)
        (self.output_dir / 'annotations').mkdir(exist_ok=True)
        (self.output_dir / 'metadata').mkdir(exist_ok=True)
    
    def download_images_from_urls(self, urls: List[str], max_images: int = None) -> List[str]:
        """
        Download images from URLs
        
        Args:
            urls: List of image URLs
            max_images: Maximum number of images to download
            
        Returns:
            List of downloaded image filenames
        """
        downloaded_files = []
        images_dir = self.output_dir / 'images'
        
        if max_images:
            urls = urls[:max_images]
        
        print(f"Downloading {len(urls)} images...")
        
        for i, url in enumerate(urls):
            try:
                # Generate filename from URL hash
                url_hash = hashlib.md5(url.encode()).hexdigest()
                filename = f"img_{url_hash}.jpg"
                filepath = images_dir / filename
                
                # Skip if already downloaded
                if filepath.exists():
                    downloaded_files.append(filename)
                    continue
                
                # Download image
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                
                # Save image
                with open(filepath, 'wb') as f:
                    f.write(response.content)
                
                # Verify image
                try:
                    with Image.open(filepath) as img:
                        img.verify()
                    downloaded_files.append(filename)
                    print(f"Downloaded {i+1}/{len(urls)}: {filename}")
                except Exception as e:
                    print(f"Invalid image {filename}: {e}")
                    filepath.unlink()  # Delete invalid image
                
            except Exception as e:
                print(f"Failed to download {url}: {e}")
                continue
        
        print(f"Successfully downloaded {len(downloaded_files)} images")
        return downloaded_files
    
    def create_annotation_template(self, image_files: List[str]) -> List[Dict]:
        """
        Create annotation template for manual labeling
        
        Args:
            image_files: List of image filenames
            
        Returns:
            List of annotation dictionaries
        """
        annotations = []
        
        for filename in image_files:
            annotation = {
                "file": filename,
                "threshold": -1,  # -1 means not labeled yet
                "entrance": -1,
                "door": -1,
                "notes": "",
                "labeler": "",
                "confidence": 0.0
            }
            annotations.append(annotation)
        
        return annotations
    
    def save_annotations_csv(self, annotations: List[Dict], filename: str = "annotations.csv"):
        """
        Save annotations to CSV file
        
        Args:
            annotations: List of annotation dictionaries
            filename: Output filename
        """
        filepath = self.output_dir / 'annotations' / filename
        
        with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['file', 'threshold', 'entrance', 'door', 'notes', 'labeler', 'confidence']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for ann in annotations:
                writer.writerow(ann)
        
        print(f"Annotations saved to: {filepath}")
    
    def save_annotations_json(self, annotations: List[Dict], filename: str = "annotations.json"):
        """
        Save annotations to JSON file
        
        Args:
            annotations: List of annotation dictionaries
            filename: Output filename
        """
        filepath = self.output_dir / 'annotations' / filename
        
        with open(filepath, 'w', encoding='utf-8') as jsonfile:
            json.dump(annotations, jsonfile, indent=2, ensure_ascii=False)
        
        print(f"Annotations saved to: {filepath}")
    
    def validate_annotations(self, annotations: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        """
        Validate annotations and separate valid/invalid ones
        
        Args:
            annotations: List of annotation dictionaries
            
        Returns:
            Tuple of (valid_annotations, invalid_annotations)
        """
        valid_annotations = []
        invalid_annotations = []
        
        for ann in annotations:
            # Check if all required fields are present and valid
            if (ann.get('threshold', -1) in [0, 1, 2] and
                ann.get('entrance', -1) in [0, 1, 2] and
                ann.get('door', -1) in [0, 1] and
                ann.get('file', '') != ''):
                valid_annotations.append(ann)
            else:
                invalid_annotations.append(ann)
        
        print(f"Valid annotations: {len(valid_annotations)}")
        print(f"Invalid annotations: {len(invalid_annotations)}")
        
        return valid_annotations, invalid_annotations
    
    def split_dataset(self, annotations: List[Dict], train_ratio: float = 0.7, 
                     val_ratio: float = 0.2, test_ratio: float = 0.1) -> Dict[str, List[Dict]]:
        """
        Split dataset into train/validation/test sets
        
        Args:
            annotations: List of valid annotations
            train_ratio: Ratio for training set
            val_ratio: Ratio for validation set
            test_ratio: Ratio for test set
            
        Returns:
            Dictionary with split datasets
        """
        import random
        random.shuffle(annotations)
        
        total = len(annotations)
        train_size = int(total * train_ratio)
        val_size = int(total * val_ratio)
        
        train_ann = annotations[:train_size]
        val_ann = annotations[train_size:train_size + val_size]
        test_ann = annotations[train_size + val_size:]
        
        splits = {
            'train': train_ann,
            'val': val_ann,
            'test': test_ann
        }
        
        print(f"Dataset split:")
        print(f"  Train: {len(train_ann)} samples ({len(train_ann)/total:.1%})")
        print(f"  Validation: {len(val_ann)} samples ({len(val_ann)/total:.1%})")
        print(f"  Test: {len(test_ann)} samples ({len(test_ann)/total:.1%})")
        
        return splits
    
    def analyze_dataset(self, annotations: List[Dict]) -> Dict:
        """
        Analyze dataset statistics
        
        Args:
            annotations: List of annotations
            
        Returns:
            Dictionary with dataset statistics
        """
        if not annotations:
            return {}
        
        # Count class distributions
        threshold_counts = {0: 0, 1: 0, 2: 0}
        entrance_counts = {0: 0, 1: 0, 2: 0}
        door_counts = {0: 0, 1: 0}
        
        for ann in annotations:
            threshold_counts[ann['threshold']] += 1
            entrance_counts[ann['entrance']] += 1
            door_counts[ann['door']] += 1
        
        # Class names
        threshold_names = ['No Threshold', 'Low Threshold', 'High Threshold']
        entrance_names = ['Flat', 'Ramp', 'Stairs']
        door_names = ['Manual', 'Automatic']
        
        analysis = {
            'total_samples': len(annotations),
            'class_distribution': {
                'threshold': {
                    name: threshold_counts[i] for i, name in enumerate(threshold_names)
                },
                'entrance': {
                    name: entrance_counts[i] for i, name in enumerate(entrance_names)
                },
                'door': {
                    name: door_counts[i] for i, name in enumerate(door_names)
                }
            },
            'class_balance': {
                'threshold': {
                    'min': min(threshold_counts.values()),
                    'max': max(threshold_counts.values()),
                    'ratio': min(threshold_counts.values()) / max(threshold_counts.values()) if max(threshold_counts.values()) > 0 else 0
                },
                'entrance': {
                    'min': min(entrance_counts.values()),
                    'max': max(entrance_counts.values()),
                    'ratio': min(entrance_counts.values()) / max(entrance_counts.values()) if max(entrance_counts.values()) > 0 else 0
                },
                'door': {
                    'min': min(door_counts.values()),
                    'max': max(door_counts.values()),
                    'ratio': min(door_counts.values()) / max(door_counts.values()) if max(door_counts.values()) > 0 else 0
                }
            }
        }
        
        return analysis
    
    def create_labeling_guide(self, output_file: str = "labeling_guide.md"):
        """
        Create labeling guide for annotators
        
        Args:
            output_file: Output filename for the guide
        """
        guide_content = """# Wheelchair Accessibility Labeling Guide

## Overview
This guide provides instructions for labeling images for wheelchair accessibility detection.

## Label Categories

### 1. Threshold (문턱)
- **0 - No Threshold**: No step or barrier at the entrance
- **1 - Low Threshold**: Small step (≤ 5cm) that may be manageable
- **2 - High Threshold**: Significant step (> 5cm) that blocks wheelchair access

### 2. Entrance Type (입구 유형)
- **0 - Flat**: Level entrance with no slope
- **1 - Ramp**: Inclined surface designed for wheelchair access
- **2 - Stairs**: Steps that prevent wheelchair access

### 3. Door Type (문 유형)
- **0 - Manual**: Door that requires manual operation (handle, push/pull)
- **1 - Automatic**: Door that opens automatically (sensor, button, or motion-activated)

## Labeling Guidelines

### Threshold Labeling
- Consider the height from ground level to the entrance
- Look for ramps or level surfaces that provide alternative access
- If multiple entrances are visible, label the main/primary entrance

### Entrance Type Labeling
- Focus on the primary access method
- If both stairs and ramp are present, label based on the main entrance
- Consider temporary or seasonal modifications

### Door Type Labeling
- Look for automatic door mechanisms (sensors, buttons, motion detection)
- Consider door width (not explicitly labeled but affects accessibility)
- If door type is unclear, choose the most restrictive option

## Quality Control
- Review each image carefully before labeling
- Use the "notes" field to document any uncertainties
- Set confidence level based on image clarity and feature visibility
- Flag difficult cases for expert review

## Examples
[Include example images with correct labels]

## Contact
For questions about labeling guidelines, contact the project team.
"""
        
        filepath = self.output_dir / 'metadata' / output_file
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(guide_content)
        
        print(f"Labeling guide saved to: {filepath}")


def main():
    parser = argparse.ArgumentParser(description='Prepare data for wheelchair accessibility detection')
    parser.add_argument('--output-dir', type=str, default='processed_data',
                       help='Output directory for processed data')
    parser.add_argument('--urls-file', type=str, default=None,
                       help='File containing image URLs (one per line)')
    parser.add_argument('--annotations-file', type=str, default=None,
                       help='Existing annotations file to process')
    parser.add_argument('--max-images', type=int, default=None,
                       help='Maximum number of images to download')
    parser.add_argument('--create-template', action='store_true',
                       help='Create annotation template for manual labeling')
    parser.add_argument('--validate', action='store_true',
                       help='Validate existing annotations')
    parser.add_argument('--split', action='store_true',
                       help='Split dataset into train/val/test')
    parser.add_argument('--analyze', action='store_true',
                       help='Analyze dataset statistics')
    
    args = parser.parse_args()
    
    # Initialize processor
    processor = AccessibilityDataProcessor(args.output_dir)
    
    # Create labeling guide
    processor.create_labeling_guide()
    
    if args.urls_file:
        # Download images from URLs
        with open(args.urls_file, 'r') as f:
            urls = [line.strip() for line in f if line.strip()]
        
        downloaded_files = processor.download_images_from_urls(urls, args.max_images)
        
        if args.create_template:
            # Create annotation template
            annotations = processor.create_annotation_template(downloaded_files)
            processor.save_annotations_csv(annotations, 'annotation_template.csv')
            processor.save_annotations_json(annotations, 'annotation_template.json')
    
    if args.annotations_file:
        # Load existing annotations
        if args.annotations_file.endswith('.csv'):
            df = pd.read_csv(args.annotations_file)
            annotations = df.to_dict('records')
        elif args.annotations_file.endswith('.json'):
            with open(args.annotations_file, 'r') as f:
                annotations = json.load(f)
        else:
            print("Unsupported annotation file format. Use CSV or JSON.")
            return
        
        if args.validate:
            # Validate annotations
            valid_ann, invalid_ann = processor.validate_annotations(annotations)
            
            # Save valid annotations
            if valid_ann:
                processor.save_annotations_csv(valid_ann, 'valid_annotations.csv')
                processor.save_annotations_json(valid_ann, 'valid_annotations.json')
            
            # Save invalid annotations for review
            if invalid_ann:
                processor.save_annotations_csv(invalid_ann, 'invalid_annotations.csv')
                processor.save_annotations_json(invalid_ann, 'invalid_annotations.json')
        
        if args.split:
            # Split dataset
            valid_ann, _ = processor.validate_annotations(annotations)
            if valid_ann:
                splits = processor.split_dataset(valid_ann)
                
                for split_name, split_ann in splits.items():
                    processor.save_annotations_csv(split_ann, f'{split_name}.csv')
                    processor.save_annotations_json(split_ann, f'{split_name}.json')
        
        if args.analyze:
            # Analyze dataset
            valid_ann, _ = processor.validate_annotations(annotations)
            if valid_ann:
                analysis = processor.analyze_dataset(valid_ann)
                
                # Save analysis
                analysis_file = processor.output_dir / 'metadata' / 'dataset_analysis.json'
                with open(analysis_file, 'w') as f:
                    json.dump(analysis, f, indent=2)
                
                print(f"Dataset analysis saved to: {analysis_file}")
                
                # Print summary
                print("\nDataset Analysis Summary:")
                print(f"Total samples: {analysis['total_samples']}")
                print("Class distributions:")
                for task, classes in analysis['class_distribution'].items():
                    print(f"  {task}: {classes}")
                print("Class balance ratios:")
                for task, balance in analysis['class_balance'].items():
                    print(f"  {task}: {balance['ratio']:.3f}")


if __name__ == "__main__":
    main()
