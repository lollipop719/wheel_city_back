#!/usr/bin/env python3
"""
Dataset Download and Processing Script for Wheelchair Accessibility Detection
Downloads and processes publicly available datasets for training
"""

import os
import requests
import zipfile
import json
import pandas as pd
from pathlib import Path
import argparse
from typing import List, Dict
import shutil


class DatasetDownloader:
    """
    Download and process accessibility datasets
    """
    
    def __init__(self, output_dir: str = "downloaded_datasets"):
        """
        Initialize dataset downloader
        
        Args:
            output_dir: Directory to save downloaded datasets
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def download_roboflow_dataset(self, dataset_url: str, api_key: str = None) -> str:
        """
        Download dataset from Roboflow Universe
        
        Args:
            dataset_url: Roboflow dataset URL
            api_key: Roboflow API key (optional)
            
        Returns:
            Path to downloaded dataset
        """
        print(f"Downloading Roboflow dataset from: {dataset_url}")
        
        # Extract dataset name from URL
        dataset_name = dataset_url.split('/')[-1]
        dataset_dir = self.output_dir / f"roboflow_{dataset_name}"
        dataset_dir.mkdir(exist_ok=True)
        
        # Note: This is a simplified version. In practice, you'd need to use Roboflow's API
        print("Note: For Roboflow datasets, please:")
        print("1. Visit the dataset URL")
        print("2. Sign up for a free Roboflow account")
        print("3. Download the dataset in your preferred format")
        print("4. Extract it to:", dataset_dir)
        
        return str(dataset_dir)
    
    def download_zenodo_dataset(self, record_id: str) -> str:
        """
        Download dataset from Zenodo
        
        Args:
            record_id: Zenodo record ID
            
        Returns:
            Path to downloaded dataset
        """
        print(f"Downloading Zenodo dataset: {record_id}")
        
        # Zenodo API endpoint
        api_url = f"https://zenodo.org/api/records/{record_id}"
        
        try:
            response = requests.get(api_url)
            response.raise_for_status()
            record = response.json()
            
            dataset_name = record.get('metadata', {}).get('title', f"zenodo_{record_id}")
            dataset_dir = self.output_dir / dataset_name.replace(' ', '_').lower()
            dataset_dir.mkdir(exist_ok=True)
            
            # Download files
            files = record.get('files', [])
            for file_info in files:
                file_url = file_info['links']['download']
                filename = file_info['key']
                filepath = dataset_dir / filename
                
                print(f"Downloading: {filename}")
                self._download_file(file_url, filepath)
                
                # Extract if it's a zip file
                if filename.endswith('.zip'):
                    self._extract_zip(filepath, dataset_dir)
            
            return str(dataset_dir)
            
        except Exception as e:
            print(f"Error downloading Zenodo dataset: {e}")
            return None
    
    def _download_file(self, url: str, filepath: Path):
        """Download a file from URL"""
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        with open(filepath, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
    
    def _extract_zip(self, zip_path: Path, extract_dir: Path):
        """Extract zip file"""
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        print(f"Extracted: {zip_path}")
    
    def process_roboflow_format(self, dataset_dir: str) -> List[Dict]:
        """
        Process Roboflow format dataset
        
        Args:
            dataset_dir: Path to Roboflow dataset
            
        Returns:
            List of processed annotations
        """
        dataset_path = Path(dataset_dir)
        annotations = []
        
        # Look for YOLO format
        yolo_dir = dataset_path / "yolo"
        if yolo_dir.exists():
            return self._process_yolo_format(yolo_dir)
        
        # Look for COCO format
        coco_file = dataset_path / "coco.json"
        if coco_file.exists():
            return self._process_coco_format(coco_file)
        
        # Look for CSV format
        csv_files = list(dataset_path.glob("*.csv"))
        if csv_files:
            return self._process_csv_format(csv_files[0])
        
        print("No recognized format found in dataset directory")
        return []
    
    def _process_yolo_format(self, yolo_dir: Path) -> List[Dict]:
        """Process YOLO format annotations"""
        annotations = []
        
        # Read class names
        classes_file = yolo_dir / "classes.txt"
        if classes_file.exists():
            with open(classes_file, 'r') as f:
                class_names = [line.strip() for line in f.readlines()]
        else:
            class_names = ["stairs", "door"]  # Default classes
        
        # Process images and labels
        images_dir = yolo_dir / "images"
        labels_dir = yolo_dir / "labels"
        
        if images_dir.exists() and labels_dir.exists():
            for img_file in images_dir.glob("*.jpg"):
                label_file = labels_dir / f"{img_file.stem}.txt"
                
                if label_file.exists():
                    # Read YOLO annotations
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                    
                    # Convert YOLO to our format
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            class_name = class_names[class_id] if class_id < len(class_names) else "unknown"
                            
                            # Map to our categories
                            threshold, entrance, door = self._map_yolo_to_accessibility(class_name)
                            
                            annotations.append({
                                "file": img_file.name,
                                "threshold": threshold,
                                "entrance": entrance,
                                "door": door,
                                "source": "roboflow_yolo",
                                "original_class": class_name
                            })
        
        return annotations
    
    def _process_coco_format(self, coco_file: Path) -> List[Dict]:
        """Process COCO format annotations"""
        annotations = []
        
        with open(coco_file, 'r') as f:
            coco_data = json.load(f)
        
        # Create category mapping
        categories = {cat['id']: cat['name'] for cat in coco_data.get('categories', [])}
        
        # Process annotations
        for ann in coco_data.get('annotations', []):
            image_id = ann['image_id']
            category_id = ann['category_id']
            category_name = categories.get(category_id, "unknown")
            
            # Find corresponding image
            image_info = next((img for img in coco_data.get('images', []) if img['id'] == image_id), None)
            if image_info:
                # Map to our categories
                threshold, entrance, door = self._map_coco_to_accessibility(category_name)
                
                annotations.append({
                    "file": image_info['file_name'],
                    "threshold": threshold,
                    "entrance": entrance,
                    "door": door,
                    "source": "coco",
                    "original_class": category_name
                })
        
        return annotations
    
    def _process_csv_format(self, csv_file: Path) -> List[Dict]:
        """Process CSV format annotations"""
        df = pd.read_csv(csv_file)
        annotations = []
        
        for _, row in df.iterrows():
            # Assume CSV has columns: filename, class, etc.
            if 'filename' in row and 'class' in row:
                threshold, entrance, door = self._map_generic_to_accessibility(row['class'])
                
                annotations.append({
                    "file": row['filename'],
                    "threshold": threshold,
                    "entrance": entrance,
                    "door": door,
                    "source": "csv",
                    "original_class": row['class']
                })
        
        return annotations
    
    def _map_yolo_to_accessibility(self, class_name: str) -> tuple:
        """Map YOLO class names to accessibility categories"""
        class_name = class_name.lower()
        
        # Default values
        threshold = 0  # No threshold
        entrance = 0   # Flat
        door = 0       # Manual
        
        if 'stairs' in class_name or 'stair' in class_name:
            entrance = 2  # Stairs
            threshold = 2  # High threshold
        elif 'ramp' in class_name:
            entrance = 1  # Ramp
            threshold = 0  # No threshold
        elif 'door' in class_name:
            door = 1 if 'auto' in class_name else 0  # Automatic or manual
        
        return threshold, entrance, door
    
    def _map_coco_to_accessibility(self, class_name: str) -> tuple:
        """Map COCO class names to accessibility categories"""
        return self._map_yolo_to_accessibility(class_name)
    
    def _map_generic_to_accessibility(self, class_name: str) -> tuple:
        """Map generic class names to accessibility categories"""
        return self._map_yolo_to_accessibility(class_name)
    
    def create_combined_dataset(self, annotations_list: List[List[Dict]], output_dir: str):
        """
        Combine multiple datasets into one
        
        Args:
            annotations_list: List of annotation lists from different datasets
            output_dir: Output directory for combined dataset
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Combine all annotations
        all_annotations = []
        for annotations in annotations_list:
            all_annotations.extend(annotations)
        
        # Create combined CSV
        df = pd.DataFrame(all_annotations)
        df.to_csv(output_path / "combined_annotations.csv", index=False)
        
        # Create train/val/test splits
        from sklearn.model_selection import train_test_split
        
        train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42)
        val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)
        
        train_df.to_csv(output_path / "train.csv", index=False)
        val_df.to_csv(output_path / "val.csv", index=False)
        test_df.to_csv(output_path / "test.csv", index=False)
        
        print(f"Combined dataset created in: {output_path}")
        print(f"Total samples: {len(all_annotations)}")
        print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")


def main():
    parser = argparse.ArgumentParser(description='Download and process accessibility datasets')
    parser.add_argument('--output-dir', type=str, default='downloaded_datasets',
                       help='Output directory for datasets')
    parser.add_argument('--zenodo-id', type=str, default='6382090',
                       help='Zenodo record ID for accessibility barriers dataset')
    parser.add_argument('--roboflow-url', type=str, 
                       default='https://universe.roboflow.com/assistive-detection/stairs-and-doors',
                       help='Roboflow dataset URL')
    parser.add_argument('--combine', action='store_true',
                       help='Combine downloaded datasets')
    
    args = parser.parse_args()
    
    downloader = DatasetDownloader(args.output_dir)
    
    print("🚀 Starting dataset download and processing...")
    
    # Download Zenodo dataset (Accessibility Barriers)
    print("\n1. Downloading Accessibility Barriers Dataset from Zenodo...")
    zenodo_path = downloader.download_zenodo_dataset(args.zenodo_id)
    
    # Download Roboflow dataset (Stairs and Doors)
    print("\n2. Processing Roboflow Stairs and Doors Dataset...")
    roboflow_path = downloader.download_roboflow_dataset(args.roboflow_url)
    
    if args.combine:
        print("\n3. Combining datasets...")
        # This would combine the datasets if they were successfully downloaded
        print("Note: Manual combination may be required after downloading datasets")
    
    print("\n✅ Dataset download process completed!")
    print(f"Check the output directory: {args.output_dir}")
    
    print("\n📋 Next Steps:")
    print("1. Review downloaded datasets")
    print("2. Manually label images if needed")
    print("3. Use data_preparation.py to process and validate annotations")
    print("4. Start training with: python train.py")


if __name__ == "__main__":
    main()
