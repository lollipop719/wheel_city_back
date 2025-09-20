"""
Training and Evaluation Scripts for Accessibility Detection Model
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from typing import Dict, List, Tuple, Optional
import os
from tqdm import tqdm
import json
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from .model import MultiTaskModel, MultiTaskLoss
from .dataset import AccessibilityDataset


class AccessibilityTrainer:
    """
    Trainer class for multi-task accessibility detection model
    """
    
    def __init__(
        self,
        model: MultiTaskModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: MultiTaskLoss,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        save_dir: str = "models",
        log_dir: str = "logs"
    ):
        """
        Initialize trainer
        
        Args:
            model: Multi-task model
            train_loader: Training data loader
            val_loader: Validation data loader
            criterion: Multi-task loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to use for training
            save_dir: Directory to save models
            log_dir: Directory to save logs
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_dir = save_dir
        self.log_dir = log_dir
        
        # Create directories
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        # Initialize tensorboard writer
        self.writer = SummaryWriter(log_dir)
        
        # Training history
        self.train_history = {
            'loss': [],
            'threshold_acc': [],
            'entrance_acc': [],
            'door_acc': []
        }
        self.val_history = {
            'loss': [],
            'threshold_acc': [],
            'entrance_acc': [],
            'door_acc': []
        }
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        correct_threshold = 0
        correct_entrance = 0
        correct_door = 0
        total_samples = 0
        
        pbar = tqdm(self.train_loader, desc="Training")
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            threshold_targets = labels['threshold'].to(self.device)
            entrance_targets = labels['entrance'].to(self.device)
            door_targets = labels['door'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            threshold_logits, entrance_logits, door_logits = self.model(images)
            
            # Compute loss
            loss, loss_dict = self.criterion(
                threshold_logits, entrance_logits, door_logits,
                threshold_targets, entrance_targets, door_targets
            )
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            total_samples += images.size(0)
            
            # Calculate accuracy
            _, threshold_pred = torch.max(threshold_logits, 1)
            _, entrance_pred = torch.max(entrance_logits, 1)
            _, door_pred = torch.max(door_logits, 1)
            
            correct_threshold += (threshold_pred == threshold_targets).sum().item()
            correct_entrance += (entrance_pred == entrance_targets).sum().item()
            correct_door += (door_pred == door_targets).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'T_Acc': f'{correct_threshold/total_samples:.3f}',
                'E_Acc': f'{correct_entrance/total_samples:.3f}',
                'D_Acc': f'{correct_door/total_samples:.3f}'
            })
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        threshold_acc = correct_threshold / total_samples
        entrance_acc = correct_entrance / total_samples
        door_acc = correct_door / total_samples
        
        return {
            'loss': avg_loss,
            'threshold_acc': threshold_acc,
            'entrance_acc': entrance_acc,
            'door_acc': door_acc
        }
    
    def validate_epoch(self) -> Dict[str, float]:
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0.0
        correct_threshold = 0
        correct_entrance = 0
        correct_door = 0
        total_samples = 0
        
        all_threshold_preds = []
        all_threshold_targets = []
        all_entrance_preds = []
        all_entrance_targets = []
        all_door_preds = []
        all_door_targets = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            for images, labels in pbar:
                images = images.to(self.device)
                threshold_targets = labels['threshold'].to(self.device)
                entrance_targets = labels['entrance'].to(self.device)
                door_targets = labels['door'].to(self.device)
                
                # Forward pass
                threshold_logits, entrance_logits, door_logits = self.model(images)
                
                # Compute loss
                loss, loss_dict = self.criterion(
                    threshold_logits, entrance_logits, door_logits,
                    threshold_targets, entrance_targets, door_targets
                )
                
                # Statistics
                total_loss += loss.item()
                total_samples += images.size(0)
                
                # Calculate accuracy
                _, threshold_pred = torch.max(threshold_logits, 1)
                _, entrance_pred = torch.max(entrance_logits, 1)
                _, door_pred = torch.max(door_logits, 1)
                
                correct_threshold += (threshold_pred == threshold_targets).sum().item()
                correct_entrance += (entrance_pred == entrance_targets).sum().item()
                correct_door += (door_pred == door_targets).sum().item()
                
                # Store predictions for detailed metrics
                all_threshold_preds.extend(threshold_pred.cpu().numpy())
                all_threshold_targets.extend(threshold_targets.cpu().numpy())
                all_entrance_preds.extend(entrance_pred.cpu().numpy())
                all_entrance_targets.extend(entrance_targets.cpu().numpy())
                all_door_preds.extend(door_pred.cpu().numpy())
                all_door_targets.extend(door_targets.cpu().numpy())
                
                # Update progress bar
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'T_Acc': f'{correct_threshold/total_samples:.3f}',
                    'E_Acc': f'{correct_entrance/total_samples:.3f}',
                    'D_Acc': f'{correct_door/total_samples:.3f}'
                })
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(self.val_loader)
        threshold_acc = correct_threshold / total_samples
        entrance_acc = correct_entrance / total_samples
        door_acc = correct_door / total_samples
        
        # Store predictions for detailed analysis
        self.val_predictions = {
            'threshold': (all_threshold_preds, all_threshold_targets),
            'entrance': (all_entrance_preds, all_entrance_targets),
            'door': (all_door_preds, all_door_targets)
        }
        
        return {
            'loss': avg_loss,
            'threshold_acc': threshold_acc,
            'entrance_acc': entrance_acc,
            'door_acc': door_acc
        }
    
    def train(self, num_epochs: int, save_best: bool = True) -> Dict[str, List[float]]:
        """
        Train the model for specified number of epochs
        
        Args:
            num_epochs: Number of epochs to train
            save_best: Whether to save the best model based on validation loss
            
        Returns:
            Training history
        """
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model: {self.model.base_model_name}")
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate_epoch()
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step()
            
            # Log metrics
            self._log_metrics(epoch, train_metrics, val_metrics)
            
            # Update history
            for key in train_metrics:
                self.train_history[key].append(train_metrics[key])
                self.val_history[key].append(val_metrics[key])
            
            # Save best model
            if save_best and val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.save_model(f"best_model_epoch_{epoch+1}.pth")
                print(f"New best model saved! Val Loss: {val_metrics['loss']:.4f}")
            
            # Print epoch summary
            print(f"Train Loss: {train_metrics['loss']:.4f}, "
                  f"Val Loss: {val_metrics['loss']:.4f}")
            print(f"Train Acc - T: {train_metrics['threshold_acc']:.3f}, "
                  f"E: {train_metrics['entrance_acc']:.3f}, "
                  f"D: {train_metrics['door_acc']:.3f}")
            print(f"Val Acc - T: {val_metrics['threshold_acc']:.3f}, "
                  f"E: {val_metrics['entrance_acc']:.3f}, "
                  f"D: {val_metrics['door_acc']:.3f}")
        
        # Save final model
        self.save_model("final_model.pth")
        
        # Close tensorboard writer
        self.writer.close()
        
        return {
            'train': self.train_history,
            'val': self.val_history
        }
    
    def _log_metrics(self, epoch: int, train_metrics: Dict, val_metrics: Dict):
        """Log metrics to tensorboard"""
        # Loss
        self.writer.add_scalar('Loss/Train', train_metrics['loss'], epoch)
        self.writer.add_scalar('Loss/Val', val_metrics['loss'], epoch)
        
        # Accuracy
        self.writer.add_scalar('Accuracy/Threshold_Train', train_metrics['threshold_acc'], epoch)
        self.writer.add_scalar('Accuracy/Threshold_Val', val_metrics['threshold_acc'], epoch)
        self.writer.add_scalar('Accuracy/Entrance_Train', train_metrics['entrance_acc'], epoch)
        self.writer.add_scalar('Accuracy/Entrance_Val', val_metrics['entrance_acc'], epoch)
        self.writer.add_scalar('Accuracy/Door_Train', train_metrics['door_acc'], epoch)
        self.writer.add_scalar('Accuracy/Door_Val', val_metrics['door_acc'], epoch)
        
        # Learning rate
        if self.scheduler:
            self.writer.add_scalar('Learning_Rate', self.optimizer.param_groups[0]['lr'], epoch)
    
    def save_model(self, filename: str):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': len(self.train_history['loss']),
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_history': self.train_history,
            'val_history': self.val_history,
            'best_val_loss': self.best_val_loss,
            'model_config': {
                'base_model': self.model.base_model_name,
                'num_threshold_classes': self.model.num_threshold_classes,
                'num_entrance_classes': self.model.num_entrance_classes,
                'num_door_classes': self.model.num_door_classes
            }
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        torch.save(checkpoint, os.path.join(self.save_dir, filename))
    
    def load_model(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.train_history = checkpoint['train_history']
        self.val_history = checkpoint['val_history']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"Model loaded from {checkpoint_path}")
        print(f"Epoch: {checkpoint['epoch']}")
        print(f"Best Val Loss: {self.best_val_loss:.4f}")
    
    def evaluate_detailed(self) -> Dict:
        """Generate detailed evaluation metrics"""
        if not hasattr(self, 'val_predictions'):
            print("No validation predictions available. Run validation first.")
            return {}
        
        results = {}
        
        # Class names
        threshold_classes = ['No Threshold', 'Low Threshold', 'High Threshold']
        entrance_classes = ['Flat', 'Ramp', 'Stairs']
        door_classes = ['Manual', 'Automatic']
        
        for task, (preds, targets) in self.val_predictions.items():
            if task == 'threshold':
                class_names = threshold_classes
            elif task == 'entrance':
                class_names = entrance_classes
            else:
                class_names = door_classes
            
            # Classification report
            report = classification_report(
                targets, preds, 
                target_names=class_names, 
                output_dict=True
            )
            
            # Confusion matrix
            cm = confusion_matrix(targets, preds)
            
            results[task] = {
                'classification_report': report,
                'confusion_matrix': cm.tolist(),
                'class_names': class_names
            }
        
        return results
    
    def plot_training_history(self, save_path: Optional[str] = None):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(self.train_history['loss'], label='Train')
        axes[0, 0].plot(self.val_history['loss'], label='Val')
        axes[0, 0].set_title('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Threshold Accuracy
        axes[0, 1].plot(self.train_history['threshold_acc'], label='Train')
        axes[0, 1].plot(self.val_history['threshold_acc'], label='Val')
        axes[0, 1].set_title('Threshold Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Entrance Accuracy
        axes[1, 0].plot(self.train_history['entrance_acc'], label='Train')
        axes[1, 0].plot(self.val_history['entrance_acc'], label='Val')
        axes[1, 0].set_title('Entrance Accuracy')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Door Accuracy
        axes[1, 1].plot(self.train_history['door_acc'], label='Train')
        axes[1, 1].plot(self.val_history['door_acc'], label='Val')
        axes[1, 1].set_title('Door Accuracy')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrices(self, save_path: Optional[str] = None):
        """Plot confusion matrices for all tasks"""
        if not hasattr(self, 'val_predictions'):
            print("No validation predictions available. Run validation first.")
            return
        
        results = self.evaluate_detailed()
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for i, (task, result) in enumerate(results.items()):
            cm = np.array(result['confusion_matrix'])
            class_names = result['class_names']
            
            sns.heatmap(
                cm, 
                annot=True, 
                fmt='d', 
                cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                ax=axes[i]
            )
            axes[i].set_title(f'{task.capitalize()} Confusion Matrix')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
