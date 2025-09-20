#!/usr/bin/env python3
"""
Inference Script for Wheelchair Accessibility Detection
Run predictions on single images or batches of images
"""

import os
import sys
import argparse
import torch
import json
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.model import create_model
from src.dataset import get_transforms
from utils.config import get_device


class AccessibilityPredictor:
    """
    Predictor class for wheelchair accessibility detection
    """
    
    def __init__(self, model_path: str, device: str = None):
        """
        Initialize predictor with trained model
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device to run inference on
        """
        self.device = device or get_device('auto')
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Get model configuration
        model_config = checkpoint['model_config']
        
        # Create model
        self.model = create_model(
            base_model=model_config['base_model'],
            num_threshold_classes=model_config['num_threshold_classes'],
            num_entrance_classes=model_config['num_entrance_classes'],
            num_door_classes=model_config['num_door_classes'],
            dropout_rate=0.5,  # Default value
            pretrained=False   # Don't need pretrained weights for inference
        )
        
        # Load trained weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Get transforms
        self.transform = get_transforms(is_training=False, image_size=224)
        
        # Class names
        self.threshold_classes = ['No Threshold', 'Low Threshold', 'High Threshold']
        self.entrance_classes = ['Flat', 'Ramp', 'Stairs']
        self.door_classes = ['Manual', 'Automatic']
        
        print(f"Model loaded from: {model_path}")
        print(f"Device: {self.device}")
        print(f"Model: {model_config['base_model']}")
    
    def predict_single(self, image_path: str) -> dict:
        """
        Predict accessibility features for a single image
        
        Args:
            image_path: Path to input image
            
        Returns:
            Dictionary with predictions and probabilities
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image=np.array(image))['image']
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            predictions = self.model.predict(image_tensor)
        
        # Convert to readable format
        result = {
            'image_path': image_path,
            'threshold': {
                'prediction': self.threshold_classes[predictions['threshold']['predictions'][0].item()],
                'confidence': predictions['threshold']['probabilities'][0].max().item(),
                'probabilities': {
                    self.threshold_classes[i]: prob.item() 
                    for i, prob in enumerate(predictions['threshold']['probabilities'][0])
                }
            },
            'entrance': {
                'prediction': self.entrance_classes[predictions['entrance']['predictions'][0].item()],
                'confidence': predictions['entrance']['probabilities'][0].max().item(),
                'probabilities': {
                    self.entrance_classes[i]: prob.item() 
                    for i, prob in enumerate(predictions['entrance']['probabilities'][0])
                }
            },
            'door': {
                'prediction': self.door_classes[predictions['door']['predictions'][0].item()],
                'confidence': predictions['door']['probabilities'][0].max().item(),
                'probabilities': {
                    self.door_classes[i]: prob.item() 
                    for i, prob in enumerate(predictions['door']['probabilities'][0])
                }
            }
        }
        
        return result
    
    def predict_batch(self, image_paths: list) -> list:
        """
        Predict accessibility features for multiple images
        
        Args:
            image_paths: List of image paths
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict_single(image_path)
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return results
    
    def predict_directory(self, directory_path: str, extensions: list = None) -> list:
        """
        Predict accessibility features for all images in a directory
        
        Args:
            directory_path: Path to directory containing images
            extensions: List of file extensions to include (default: common image formats)
            
        Returns:
            List of prediction dictionaries
        """
        if extensions is None:
            extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif']
        
        image_paths = []
        for ext in extensions:
            image_paths.extend(Path(directory_path).glob(f'*{ext}'))
            image_paths.extend(Path(directory_path).glob(f'*{ext.upper()}'))
        
        return self.predict_batch([str(p) for p in image_paths])
    
    def visualize_prediction(self, image_path: str, save_path: str = None):
        """
        Visualize prediction results with image and confidence scores
        
        Args:
            image_path: Path to input image
            save_path: Path to save visualization (optional)
        """
        # Get prediction
        result = self.predict_single(image_path)
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Show image
        ax1.imshow(image)
        ax1.set_title('Input Image', fontsize=14)
        ax1.axis('off')
        
        # Show predictions
        ax2.axis('off')
        
        # Threshold prediction
        threshold_text = f"Threshold: {result['threshold']['prediction']}\n"
        threshold_text += f"Confidence: {result['threshold']['confidence']:.3f}\n\n"
        
        # Entrance prediction
        entrance_text = f"Entrance: {result['entrance']['prediction']}\n"
        entrance_text += f"Confidence: {result['entrance']['confidence']:.3f}\n\n"
        
        # Door prediction
        door_text = f"Door: {result['door']['prediction']}\n"
        door_text += f"Confidence: {result['door']['confidence']:.3f}"
        
        full_text = threshold_text + entrance_text + door_text
        
        ax2.text(0.1, 0.5, full_text, fontsize=12, verticalalignment='center',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        
        plt.show()
        
        return result


def main():
    parser = argparse.ArgumentParser(description='Run inference on wheelchair accessibility detection')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--image', type=str, default=None,
                       help='Path to single image for prediction')
    parser.add_argument('--directory', type=str, default=None,
                       help='Path to directory containing images')
    parser.add_argument('--output', type=str, default='predictions.json',
                       help='Path to save prediction results')
    parser.add_argument('--visualize', action='store_true',
                       help='Show visualization for single image')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use for inference (auto, cuda, cpu)')
    
    args = parser.parse_args()
    
    # Initialize predictor
    device = get_device(args.device)
    predictor = AccessibilityPredictor(args.model, device)
    
    # Run inference
    if args.image:
        # Single image prediction
        print(f"Running prediction on: {args.image}")
        result = predictor.predict_single(args.image)
        
        # Print results
        print("\n" + "="*50)
        print("PREDICTION RESULTS")
        print("="*50)
        print(f"Image: {result['image_path']}")
        print(f"Threshold: {result['threshold']['prediction']} (confidence: {result['threshold']['confidence']:.3f})")
        print(f"Entrance: {result['entrance']['prediction']} (confidence: {result['entrance']['confidence']:.3f})")
        print(f"Door: {result['door']['prediction']} (confidence: {result['door']['confidence']:.3f})")
        
        # Show detailed probabilities
        print("\nDetailed Probabilities:")
        print("Threshold:", result['threshold']['probabilities'])
        print("Entrance:", result['entrance']['probabilities'])
        print("Door:", result['door']['probabilities'])
        
        # Visualize if requested
        if args.visualize:
            predictor.visualize_prediction(args.image)
        
        # Save results
        with open(args.output, 'w') as f:
            json.dump([result], f, indent=2)
    
    elif args.directory:
        # Directory prediction
        print(f"Running prediction on directory: {args.directory}")
        results = predictor.predict_directory(args.directory)
        
        # Print summary
        print(f"\nProcessed {len(results)} images")
        
        # Count predictions
        threshold_counts = {}
        entrance_counts = {}
        door_counts = {}
        
        for result in results:
            if 'error' not in result:
                threshold_counts[result['threshold']['prediction']] = threshold_counts.get(result['threshold']['prediction'], 0) + 1
                entrance_counts[result['entrance']['prediction']] = entrance_counts.get(result['entrance']['prediction'], 0) + 1
                door_counts[result['door']['prediction']] = door_counts.get(result['door']['prediction'], 0) + 1
        
        print("\nPrediction Summary:")
        print("Threshold:", threshold_counts)
        print("Entrance:", entrance_counts)
        print("Door:", door_counts)
        
        # Save results
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
    
    else:
        print("Please specify either --image or --directory")
        return
    
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
