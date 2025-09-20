"""
Wheelchair Accessibility Detection Package
"""

from .dataset import AccessibilityDataset, get_transforms, create_dataloader
from .model import MultiTaskModel, MultiTaskLoss, FocalLoss, create_model
from .trainer import AccessibilityTrainer

__version__ = "1.0.0"
__author__ = "Accessibility Detection Team"

__all__ = [
    "AccessibilityDataset",
    "get_transforms", 
    "create_dataloader",
    "MultiTaskModel",
    "MultiTaskLoss",
    "FocalLoss",
    "create_model",
    "AccessibilityTrainer"
]
