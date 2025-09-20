#!/usr/bin/env python3
"""
Standalone Evaluation Script for Wheelchair Accessibility Detection
Evaluate trained model on test dataset and generate comprehensive reports
"""

import os
import sys
import argparse
import torch
import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_recall_fscore_support
import pandas as pd

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.model import create_model
from src.dataset import AccessibilityDataset, get_transforms, create_dataloader
from utils.config import get_device


class ModelEvaluator:
    """
    Comprehensive model evaluator for accessibility detection
    """
    
    def __init__(self, model_path: str, device: str = None):
        """
        Initialize evaluator with trained model
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device to run evaluation on
        """
        self.device = device or get_device('auto')
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Get model configuration
        self.model_config = checkpoint['model_config']
        
        # Create model
        self.model = create_model(
            base_model=self.model_config['base_model'],
            num_threshold_classes=self.model_config['num_threshold_classes'],
            num_entrance_classes=self.model_config['num_entrance_classes'],
            num_door_classes=self.model_config['num_door_classes'],
            dropout_rate=0.5,
            pretrained=False
        )
        
        # Load trained weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Class names
        self.threshold_classes = ['No Threshold', 'Low Threshold', 'High Threshold']
        self.entrance_classes = ['Flat', 'Ramp', 'Stairs']
        self.door_classes = ['Manual', 'Automatic']
        
        print(f"Model loaded from: {model_path}")
        print(f"Device: {self.device}")
        print(f"Model: {self.model_config['base_model']}")
    
    def evaluate_dataset(self, dataset: AccessibilityDataset) -> dict:
        """
        Evaluate model on a dataset
        
        Args:
            dataset: Dataset to evaluate on
            
        Returns:
            Dictionary with evaluation results
        """
        dataloader = create_dataloader(
            dataset, 
            batch_size=32, 
            shuffle=False, 
            num_workers=4
        )
        
        all_threshold_preds = []
        all_threshold_targets = []
        all_entrance_preds = []
        all_entrance_targets = []
        all_door_preds = []
        all_door_targets = []
        
        total_samples = 0
        
        print("Running evaluation...")
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(dataloader):
                images = images.to(self.device)
                threshold_targets = labels['threshold'].to(self.device)
                entrance_targets = labels['entrance'].to(self.device)
                door_targets = labels['door'].to(self.device)
                
                # Forward pass
                threshold_logits, entrance_logits, door_logits = self.model(images)
                
                # Get predictions
                _, threshold_pred = torch.max(threshold_logits, 1)
                _, entrance_pred = torch.max(entrance_logits, 1)
                _, door_pred = torch.max(door_logits, 1)
                
                # Store predictions
                all_threshold_preds.extend(threshold_pred.cpu().numpy())
                all_threshold_targets.extend(threshold_targets.cpu().numpy())
                all_entrance_preds.extend(entrance_pred.cpu().numpy())
                all_entrance_targets.extend(entrance_targets.cpu().numpy())
                all_door_preds.extend(door_pred.cpu().numpy())
                all_door_targets.extend(door_targets.cpu().numpy())
                
                total_samples += images.size(0)
                
                if (batch_idx + 1) % 10 == 0:
                    print(f"Processed {batch_idx + 1}/{len(dataloader)} batches")
        
        print(f"Evaluation completed on {total_samples} samples")
        
        # Calculate metrics for each task
        results = {}
        
        tasks = [
            ('threshold', all_threshold_preds, all_threshold_targets, self.threshold_classes),
            ('entrance', all_entrance_preds, all_entrance_targets, self.entrance_classes),
            ('door', all_door_preds, all_door_targets, self.door_classes)
        ]
        
        for task_name, preds, targets, class_names in tasks:
            # Basic metrics
            accuracy = accuracy_score(targets, preds)
            precision, recall, f1, support = precision_recall_fscore_support(
                targets, preds, average='weighted'
            )
            
            # Per-class metrics
            precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
                targets, preds, average=None
            )
            
            # Confusion matrix
            cm = confusion_matrix(targets, preds)
            
            # Classification report
            report = classification_report(
                targets, preds, 
                target_names=class_names, 
                output_dict=True
            )
            
            results[task_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'support': support,
                'per_class_metrics': {
                    'precision': precision_per_class.tolist(),
                    'recall': recall_per_class.tolist(),
                    'f1_score': f1_per_class.tolist(),
                    'support': support_per_class.tolist()
                },
                'confusion_matrix': cm.tolist(),
                'classification_report': report,
                'class_names': class_names
            }
        
        return results
    
    def plot_confusion_matrices(self, results: dict, save_path: str = None):
        """
        Plot confusion matrices for all tasks
        
        Args:
            results: Evaluation results
            save_path: Path to save plot
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        for i, (task_name, result) in enumerate(results.items()):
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
            axes[i].set_title(f'{task_name.capitalize()} Confusion Matrix\nAccuracy: {result["accuracy"]:.3f}')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrices saved to: {save_path}")
        
        plt.show()
    
    def plot_class_distribution(self, results: dict, save_path: str = None):
        """
        Plot class distribution and performance metrics
        
        Args:
            results: Evaluation results
            save_path: Path to save plot
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        for i, (task_name, result) in enumerate(results.items()):
            class_names = result['class_names']
            support = result['per_class_metrics']['support']
            f1_scores = result['per_class_metrics']['f1_score']
            
            # Class distribution
            axes[0, i].bar(class_names, support)
            axes[0, i].set_title(f'{task_name.capitalize()} Class Distribution')
            axes[0, i].set_ylabel('Number of Samples')
            axes[0, i].tick_params(axis='x', rotation=45)
            
            # F1 scores per class
            axes[1, i].bar(class_names, f1_scores)
            axes[1, i].set_title(f'{task_name.capitalize()} F1 Scores per Class')
            axes[1, i].set_ylabel('F1 Score')
            axes[1, i].set_ylim(0, 1)
            axes[1, i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Class distribution plot saved to: {save_path}")
        
        plt.show()
    
    def generate_report(self, results: dict, save_path: str = None) -> str:
        """
        Generate comprehensive evaluation report
        
        Args:
            results: Evaluation results
            save_path: Path to save report
            
        Returns:
            Report string
        """
        report = []
        report.append("=" * 80)
        report.append("WHEELCHAIR ACCESSIBILITY DETECTION - MODEL EVALUATION REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Model information
        report.append("MODEL INFORMATION:")
        report.append(f"  Base Model: {self.model_config['base_model']}")
        report.append(f"  Device: {self.device}")
        report.append("")
        
        # Overall performance
        report.append("OVERALL PERFORMANCE:")
        overall_accuracy = np.mean([result['accuracy'] for result in results.values()])
        overall_f1 = np.mean([result['f1_score'] for result in results.values()])
        report.append(f"  Average Accuracy: {overall_accuracy:.4f}")
        report.append(f"  Average F1 Score: {overall_f1:.4f}")
        report.append("")
        
        # Task-specific performance
        for task_name, result in results.items():
            report.append(f"{task_name.upper()} TASK:")
            report.append(f"  Accuracy: {result['accuracy']:.4f}")
            report.append(f"  Precision: {result['precision']:.4f}")
            report.append(f"  Recall: {result['recall']:.4f}")
            report.append(f"  F1 Score: {result['f1_score']:.4f}")
            report.append("")
            
            # Per-class performance
            report.append(f"  Per-Class Performance:")
            for i, class_name in enumerate(result['class_names']):
                precision = result['per_class_metrics']['precision'][i]
                recall = result['per_class_metrics']['recall'][i]
                f1 = result['per_class_metrics']['f1_score'][i]
                support = result['per_class_metrics']['support'][i]
                report.append(f"    {class_name}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}, Support={support}")
            report.append("")
        
        # Detailed classification reports
        for task_name, result in results.items():
            report.append(f"{task_name.upper()} DETAILED CLASSIFICATION REPORT:")
            report.append("-" * 50)
            
            # Convert classification report to string
            report_dict = result['classification_report']
            df = pd.DataFrame(report_dict).transpose()
            report.append(df.to_string())
            report.append("")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Report saved to: {save_path}")
        
        return report_text


def main():
    parser = argparse.ArgumentParser(description='Evaluate wheelchair accessibility detection model')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--test-csv', type=str, required=True,
                       help='Path to test CSV file')
    parser.add_argument('--img-dir', type=str, required=True,
                       help='Path to images directory')
    parser.add_argument('--output-dir', type=str, default='evaluation_results',
                       help='Output directory for results')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use for evaluation (auto, cuda, cpu)')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize evaluator
    device = get_device(args.device)
    evaluator = ModelEvaluator(args.model, device)
    
    # Load test dataset
    print("Loading test dataset...")
    test_transform = get_transforms(is_training=False, image_size=224)
    test_dataset = AccessibilityDataset.from_csv(
        args.img_dir, 
        args.test_csv, 
        transform=test_transform, 
        is_training=False
    )
    
    print(f"Test dataset: {len(test_dataset)} samples")
    
    # Run evaluation
    results = evaluator.evaluate_dataset(test_dataset)
    
    # Generate plots
    print("Generating plots...")
    evaluator.plot_confusion_matrices(
        results, 
        os.path.join(args.output_dir, 'confusion_matrices.png')
    )
    
    evaluator.plot_class_distribution(
        results, 
        os.path.join(args.output_dir, 'class_distribution.png')
    )
    
    # Generate report
    print("Generating evaluation report...")
    report = evaluator.generate_report(
        results, 
        os.path.join(args.output_dir, 'evaluation_report.txt')
    )
    
    # Save results as JSON
    json_path = os.path.join(args.output_dir, 'evaluation_results.json')
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nEvaluation completed!")
    print(f"Results saved to: {args.output_dir}")
    print(f"JSON results: {json_path}")
    
    # Print summary
    print("\n" + "="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    for task_name, result in results.items():
        print(f"{task_name.capitalize()}: Accuracy={result['accuracy']:.3f}, F1={result['f1_score']:.3f}")


if __name__ == "__main__":
    main()
