"""
Multi-task Model for Wheelchair Accessibility Detection
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Dict, Tuple, Optional
import torch.nn.functional as F


class MultiTaskModel(nn.Module):
    """
    Multi-task model for accessibility detection:
    - Threshold classification (3 classes: none, low, high)
    - Entrance type classification (3 classes: flat, ramp, stairs)
    - Door type classification (2 classes: manual, automatic)
    """
    
    def __init__(
        self, 
        base_model: str = "resnet18",
        num_threshold_classes: int = 3,
        num_entrance_classes: int = 3,
        num_door_classes: int = 2,
        dropout_rate: float = 0.5,
        pretrained: bool = True
    ):
        """
        Args:
            base_model: Backbone model name ('resnet18', 'resnet34', 'resnet50', 'efficientnet_b0')
            num_threshold_classes: Number of threshold classes
            num_entrance_classes: Number of entrance type classes
            num_door_classes: Number of door type classes
            dropout_rate: Dropout rate for classification heads
            pretrained: Whether to use pretrained weights
        """
        super(MultiTaskModel, self).__init__()
        
        self.base_model_name = base_model
        self.num_threshold_classes = num_threshold_classes
        self.num_entrance_classes = num_entrance_classes
        self.num_door_classes = num_door_classes
        
        # Build backbone
        self.backbone = self._build_backbone(base_model, pretrained)
        
        # Get feature dimension
        if base_model.startswith('resnet'):
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()  # Remove final classification layer
        elif base_model.startswith('efficientnet'):
            in_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported base model: {base_model}")
        
        # Shared feature processing
        self.shared_fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate)
        )
        
        # Task-specific heads
        self.threshold_head = nn.Linear(256, num_threshold_classes)
        self.entrance_head = nn.Linear(256, num_entrance_classes)
        self.door_head = nn.Linear(256, num_door_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _build_backbone(self, model_name: str, pretrained: bool) -> nn.Module:
        """Build the backbone model"""
        if model_name == "resnet18":
            return models.resnet18(pretrained=pretrained)
        elif model_name == "resnet34":
            return models.resnet34(pretrained=pretrained)
        elif model_name == "resnet50":
            return models.resnet50(pretrained=pretrained)
        elif model_name == "efficientnet_b0":
            return models.efficientnet_b0(pretrained=pretrained)
        else:
            raise ValueError(f"Unsupported model: {model_name}")
    
    def _initialize_weights(self):
        """Initialize weights for the classification heads"""
        for m in [self.shared_fc, self.threshold_head, self.entrance_head, self.door_head]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, 3, height, width)
            
        Returns:
            Tuple of (threshold_logits, entrance_logits, door_logits)
        """
        # Extract features using backbone
        features = self.backbone(x)
        
        # Process through shared layers
        shared_features = self.shared_fc(features)
        
        # Generate task-specific predictions
        threshold_logits = self.threshold_head(shared_features)
        entrance_logits = self.entrance_head(shared_features)
        door_logits = self.door_head(shared_features)
        
        return threshold_logits, entrance_logits, door_logits
    
    def predict(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Make predictions with probabilities
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary with predictions and probabilities
        """
        self.eval()
        with torch.no_grad():
            threshold_logits, entrance_logits, door_logits = self.forward(x)
            
            return {
                'threshold': {
                    'logits': threshold_logits,
                    'probabilities': F.softmax(threshold_logits, dim=1),
                    'predictions': torch.argmax(threshold_logits, dim=1)
                },
                'entrance': {
                    'logits': entrance_logits,
                    'probabilities': F.softmax(entrance_logits, dim=1),
                    'predictions': torch.argmax(entrance_logits, dim=1)
                },
                'door': {
                    'logits': door_logits,
                    'probabilities': F.softmax(door_logits, dim=1),
                    'predictions': torch.argmax(door_logits, dim=1)
                }
            }


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance
    """
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class MultiTaskLoss(nn.Module):
    """
    Combined loss for multi-task learning
    """
    
    def __init__(
        self, 
        threshold_weight: float = 1.0,
        entrance_weight: float = 1.0,
        door_weight: float = 1.0,
        use_focal_loss: bool = False,
        focal_alpha: float = 1.0,
        focal_gamma: float = 2.0
    ):
        super(MultiTaskLoss, self).__init__()
        
        self.threshold_weight = threshold_weight
        self.entrance_weight = entrance_weight
        self.door_weight = door_weight
        
        if use_focal_loss:
            self.threshold_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
            self.entrance_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
            self.door_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        else:
            self.threshold_loss = nn.CrossEntropyLoss()
            self.entrance_loss = nn.CrossEntropyLoss()
            self.door_loss = nn.CrossEntropyLoss()
    
    def forward(
        self, 
        threshold_logits: torch.Tensor,
        entrance_logits: torch.Tensor,
        door_logits: torch.Tensor,
        threshold_targets: torch.Tensor,
        entrance_targets: torch.Tensor,
        door_targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute multi-task loss
        
        Returns:
            Total loss and individual losses
        """
        threshold_loss = self.threshold_loss(threshold_logits, threshold_targets)
        entrance_loss = self.entrance_loss(entrance_logits, entrance_targets)
        door_loss = self.door_loss(door_logits, door_targets)
        
        total_loss = (
            self.threshold_weight * threshold_loss +
            self.entrance_weight * entrance_loss +
            self.door_weight * door_loss
        )
        
        losses = {
            'total': total_loss,
            'threshold': threshold_loss,
            'entrance': entrance_loss,
            'door': door_loss
        }
        
        return total_loss, losses


def create_model(
    base_model: str = "resnet18",
    num_threshold_classes: int = 3,
    num_entrance_classes: int = 3,
    num_door_classes: int = 2,
    dropout_rate: float = 0.5,
    pretrained: bool = True
) -> MultiTaskModel:
    """
    Factory function to create a multi-task model
    
    Args:
        base_model: Backbone model name
        num_threshold_classes: Number of threshold classes
        num_entrance_classes: Number of entrance type classes
        num_door_classes: Number of door type classes
        dropout_rate: Dropout rate
        pretrained: Whether to use pretrained weights
        
    Returns:
        MultiTaskModel instance
    """
    return MultiTaskModel(
        base_model=base_model,
        num_threshold_classes=num_threshold_classes,
        num_entrance_classes=num_entrance_classes,
        num_door_classes=num_door_classes,
        dropout_rate=dropout_rate,
        pretrained=pretrained
    )
