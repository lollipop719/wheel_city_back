"""
Accessibility Dataset for Wheelchair Access Detection
Multi-task learning dataset for threshold, entrance type, and door type classification
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
from typing import Dict, List, Tuple, Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2


class AccessibilityDataset(Dataset):
    """
    Dataset for accessibility detection with multi-task labels:
    - Threshold: 0=no threshold, 1=low threshold, 2=high threshold
    - Entrance: 0=flat, 1=ramp, 2=stairs
    - Door: 0=manual, 1=automatic
    """
    
    def __init__(
        self, 
        img_dir: str, 
        annotations: List[Dict], 
        transform: Optional[A.Compose] = None,
        is_training: bool = True
    ):
        """
        Args:
            img_dir: Directory containing images
            annotations: List of annotation dictionaries
            transform: Albumentations transform pipeline
            is_training: Whether this is training data (affects augmentation)
        """
        self.img_dir = img_dir
        self.annotations = annotations
        self.transform = transform
        self.is_training = is_training
        
        # Validate annotations
        self._validate_annotations()
    
    def _validate_annotations(self):
        """Validate annotation format"""
        required_keys = ['file', 'threshold', 'entrance', 'door']
        for i, ann in enumerate(self.annotations):
            for key in required_keys:
                if key not in ann:
                    raise ValueError(f"Missing key '{key}' in annotation {i}")
            
            # Validate label ranges
            if not (0 <= ann['threshold'] <= 2):
                raise ValueError(f"Invalid threshold value {ann['threshold']} in annotation {i}")
            if not (0 <= ann['entrance'] <= 2):
                raise ValueError(f"Invalid entrance value {ann['entrance']} in annotation {i}")
            if not (0 <= ann['door'] <= 1):
                raise ValueError(f"Invalid door value {ann['door']} in annotation {i}")
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        ann = self.annotations[idx]
        img_path = os.path.join(self.img_dir, ann["file"])
        
        # Load image
        try:
            image = Image.open(img_path).convert("RGB")
            image = np.array(image)
        except Exception as e:
            raise RuntimeError(f"Error loading image {img_path}: {e}")
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]
        else:
            # Default transform if none provided
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Return image and labels
        return image, {
            "threshold": torch.tensor(ann["threshold"], dtype=torch.long),
            "entrance": torch.tensor(ann["entrance"], dtype=torch.long),
            "door": torch.tensor(ann["door"], dtype=torch.long),
        }
    
    @classmethod
    def from_csv(cls, img_dir: str, csv_path: str, transform: Optional[A.Compose] = None, is_training: bool = True):
        """Create dataset from CSV file"""
        df = pd.read_csv(csv_path)
        annotations = df.to_dict('records')
        return cls(img_dir, annotations, transform, is_training)
    
    @classmethod
    def from_json(cls, img_dir: str, json_path: str, transform: Optional[A.Compose] = None, is_training: bool = True):
        """Create dataset from JSON file"""
        with open(json_path, 'r') as f:
            annotations = json.load(f)
        return cls(img_dir, annotations, transform, is_training)


def get_transforms(is_training: bool = True, image_size: int = 224) -> A.Compose:
    """
    Get data augmentation transforms
    
    Args:
        is_training: Whether to apply training augmentations
        image_size: Target image size
    
    Returns:
        Albumentations transform pipeline
    """
    if is_training:
        transform = A.Compose([
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.3),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=0.5
            ),
            # A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),  # Removed due to parameter error
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    else:
        transform = A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    return transform


def create_dataloader(
    dataset: AccessibilityDataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True
) -> DataLoader:
    """Create DataLoader for the dataset"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )


# Import numpy here to avoid circular imports
import numpy as np
