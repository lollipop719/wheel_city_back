#!/usr/bin/env python3
"""
Main Training Script for Wheelchair Accessibility Detection
Multi-task learning for threshold, entrance type, and door type classification
"""

import os
import sys
import argparse
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml
from pathlib import Path

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.model import create_model, MultiTaskLoss
from src.dataset import AccessibilityDataset, get_transforms, create_dataloader
from src.trainer import AccessibilityTrainer
from utils.config import load_config, get_device, create_directories


def create_optimizer(model, config):
    """Create optimizer based on configuration"""
    if config.training.optimizer == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay
        )
    elif config.training.optimizer == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            momentum=0.9
        )
    else:
        raise ValueError(f"Unsupported optimizer: {config.training.optimizer}")
    
    return optimizer


def create_scheduler(optimizer, config):
    """Create learning rate scheduler based on configuration"""
    scheduler_type = config.training.scheduler
    scheduler_params = config.training.scheduler_params.get(scheduler_type, {})
    
    if scheduler_type == 'cosine':
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, **scheduler_params)
    elif scheduler_type == 'step':
        return optim.lr_scheduler.StepLR(optimizer, **scheduler_params)
    elif scheduler_type == 'plateau':
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, **scheduler_params)
    else:
        return None


def main():
    parser = argparse.ArgumentParser(description='Train Wheelchair Accessibility Detection Model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--data-dir', type=str, default=None,
                       help='Override data directory from config')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Override output directory from config')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.data_dir:
        config.data.img_dir = args.data_dir
    if args.output_dir:
        config.paths.save_dir = args.output_dir
    
    # Setup device
    device = get_device(config.device)
    print(f"Using device: {device}")
    
    # Create directories
    create_directories(config)
    
    # Load data
    print("Loading datasets...")
    
    # Get transforms
    train_transform = get_transforms(is_training=True, image_size=config.data.image_size)
    val_transform = get_transforms(is_training=False, image_size=config.data.image_size)
    
    # Load datasets
    try:
        train_dataset = AccessibilityDataset.from_csv(
            config.data.img_dir, 
            config.data.train_csv, 
            transform=train_transform, 
            is_training=True
        )
        val_dataset = AccessibilityDataset.from_csv(
            config.data.img_dir, 
            config.data.val_csv, 
            transform=val_transform, 
            is_training=False
        )
    except FileNotFoundError as e:
        print(f"Data files not found: {e}")
        print("Please ensure the following files exist:")
        print(f"  - {config.data.train_csv}")
        print(f"  - {config.data.val_csv}")
        print(f"  - {config.data.img_dir}")
        print("\nYou can create sample data using: python create_sample_data.py")
        return
    
    print(f"Train dataset: {len(train_dataset)} samples")
    print(f"Validation dataset: {len(val_dataset)} samples")
    
    # Create data loaders
    train_loader = create_dataloader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=True,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory
    )
    
    val_loader = create_dataloader(
        val_dataset,
        batch_size=config.data.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory
    )
    
    # Create model
    print(f"Creating model: {config.model.base_model}")
    model = create_model(
        base_model=config.model.base_model,
        num_threshold_classes=config.model.num_threshold_classes,
        num_entrance_classes=config.model.num_entrance_classes,
        num_door_classes=config.model.num_door_classes,
        dropout_rate=config.model.dropout_rate,
        pretrained=config.model.pretrained
    )
    
    # Create loss function
    criterion = MultiTaskLoss(
        threshold_weight=config.loss.threshold_weight,
        entrance_weight=config.loss.entrance_weight,
        door_weight=config.loss.door_weight,
        use_focal_loss=config.loss.use_focal_loss,
        focal_alpha=config.loss.focal_alpha,
        focal_gamma=config.loss.focal_gamma
    )
    
    # Create optimizer
    optimizer = create_optimizer(model, config)
    
    # Create scheduler
    scheduler = create_scheduler(optimizer, config)
    
    # Create trainer
    trainer = AccessibilityTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_dir=config.paths.save_dir,
        log_dir=config.paths.log_dir
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_model(args.resume)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Start training
    print(f"\nStarting training for {config.training.num_epochs} epochs...")
    history = trainer.train(
        num_epochs=config.training.num_epochs,
        save_best=True
    )
    
    # Generate evaluation report
    print("\nGenerating evaluation report...")
    results = trainer.evaluate_detailed()
    
    # Save results
    results_path = os.path.join(config.paths.results_dir, 'evaluation_results.json')
    os.makedirs(config.paths.results_dir, exist_ok=True)
    
    import json
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot training history
    history_plot_path = os.path.join(config.paths.results_dir, 'training_history.png')
    trainer.plot_training_history(save_path=history_plot_path)
    
    # Plot confusion matrices
    cm_plot_path = os.path.join(config.paths.results_dir, 'confusion_matrices.png')
    trainer.plot_confusion_matrices(save_path=cm_plot_path)
    
    print(f"\nTraining completed!")
    print(f"Results saved to: {config.paths.results_dir}")
    print(f"Model saved to: {config.paths.save_dir}")
    print(f"Logs saved to: {config.paths.log_dir}")


if __name__ == "__main__":
    main()
