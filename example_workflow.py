#!/usr/bin/env python3
"""
Example Workflow Script for Wheelchair Accessibility Detection
Demonstrates the complete pipeline from data creation to inference
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def run_command(command, description):
    """Run a command and print the result"""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"{'='*60}")
    print(f"Running: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✅ Success!")
        if result.stdout:
            print("Output:", result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print("❌ Error!")
        print("Error:", e.stderr)
        return False

def main():
    parser = argparse.ArgumentParser(description='Run complete wheelchair accessibility detection workflow')
    parser.add_argument('--skip-data-creation', action='store_true',
                       help='Skip sample data creation (use existing data)')
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip training (use existing model)')
    parser.add_argument('--num-samples', type=int, default=50,
                       help='Number of sample images to create')
    parser.add_argument('--epochs', type=int, default=5,
                       help='Number of training epochs')
    
    args = parser.parse_args()
    
    print("🚀 Starting Wheelchair Accessibility Detection Workflow")
    print(f"Configuration:")
    print(f"  - Sample data: {not args.skip_data_creation}")
    print(f"  - Training: {not args.skip_training}")
    print(f"  - Number of samples: {args.num_samples}")
    print(f"  - Training epochs: {args.epochs}")
    
    # Step 1: Create sample data
    if not args.skip_data_creation:
        success = run_command(
            f"python create_sample_data.py --num-samples {args.num_samples} --output-dir data",
            "Creating Sample Data"
        )
        if not success:
            print("❌ Failed to create sample data. Exiting.")
            return
    else:
        print("\n⏭️  Skipping sample data creation")
    
    # Step 2: Train the model
    if not args.skip_training:
        # Update config for quick training
        config_content = f"""# Configuration file for Wheelchair Accessibility Detection

# Data Configuration
data:
  train_csv: "data/train.csv"
  val_csv: "data/val.csv"
  test_csv: "data/test.csv"
  img_dir: "data/images"
  image_size: 224
  batch_size: 8
  num_workers: 2
  pin_memory: true

# Model Configuration
model:
  base_model: "resnet18"
  num_threshold_classes: 3
  num_entrance_classes: 3
  num_door_classes: 2
  dropout_rate: 0.5
  pretrained: true

# Training Configuration
training:
  num_epochs: {args.epochs}
  learning_rate: 0.001
  weight_decay: 1e-4
  optimizer: "adam"
  scheduler: "cosine"
  scheduler_params:
    cosine:
      T_max: {args.epochs}
    step:
      step_size: 30
      gamma: 0.1
    plateau:
      patience: 10
      factor: 0.5

# Loss Configuration
loss:
  threshold_weight: 1.0
  entrance_weight: 1.0
  door_weight: 1.0
  use_focal_loss: false
  focal_alpha: 1.0
  focal_gamma: 2.0

# Data Augmentation
augmentation:
  horizontal_flip: 0.5
  random_rotate90: 0.3
  brightness_contrast:
    brightness_limit: 0.2
    contrast_limit: 0.2
    p: 0.5
  hue_saturation:
    hue_shift_limit: 20
    sat_shift_limit: 30
    val_shift_limit: 20
    p: 0.5
  gauss_noise:
    var_limit: [10.0, 50.0]
    p: 0.3

# Paths
paths:
  save_dir: "models"
  log_dir: "logs"
  results_dir: "results"

# Device
device: "auto"

# Logging
logging:
  log_interval: 10
  save_interval: 10
  tensorboard: true
"""
        
        with open('configs/example_config.yaml', 'w') as f:
            f.write(config_content)
        
        success = run_command(
            "python train.py --config configs/example_config.yaml",
            "Training the Model"
        )
        if not success:
            print("❌ Failed to train model. Exiting.")
            return
    else:
        print("\n⏭️  Skipping training")
    
    # Step 3: Run inference on sample images
    model_path = "models/best_model_epoch_1.pth"
    if not os.path.exists(model_path):
        # Try to find any model file
        model_files = list(Path("models").glob("*.pth"))
        if model_files:
            model_path = str(model_files[0])
        else:
            print("❌ No trained model found. Please train a model first.")
            return
    
    # Find a sample image
    sample_images = list(Path("data/images").glob("*.jpg"))
    if not sample_images:
        print("❌ No sample images found. Please create sample data first.")
        return
    
    sample_image = str(sample_images[0])
    
    success = run_command(
        f"python inference.py --model {model_path} --image {sample_image} --visualize",
        "Running Inference on Sample Image"
    )
    if not success:
        print("❌ Failed to run inference. Exiting.")
        return
    
    # Step 4: Evaluate the model
    success = run_command(
        f"python evaluate.py --model {model_path} --test-csv data/test.csv --img-dir data/images --output-dir evaluation_results",
        "Evaluating the Model"
    )
    if not success:
        print("❌ Failed to evaluate model.")
    
    # Step 5: Show results summary
    print(f"\n{'='*60}")
    print("🎉 WORKFLOW COMPLETED SUCCESSFULLY!")
    print(f"{'='*60}")
    print("\n📁 Generated Files:")
    print("  - data/images/: Sample images")
    print("  - data/*.csv: Annotation files")
    print("  - models/: Trained model checkpoints")
    print("  - logs/: Training logs (use 'tensorboard --logdir logs' to view)")
    print("  - results/: Training plots and metrics")
    print("  - evaluation_results/: Model evaluation results")
    
    print("\n🔍 Next Steps:")
    print("  1. View training progress: tensorboard --logdir logs")
    print("  2. Test on your own images: python inference.py --model models/best_model_epoch_X.pth --image your_image.jpg")
    print("  3. Evaluate on real data: python evaluate.py --model models/best_model_epoch_X.pth --test-csv your_test.csv --img-dir your_images/")
    print("  4. Prepare real data: python data_preparation.py --help")
    
    print("\n📚 Documentation:")
    print("  - README.md: Complete usage guide")
    print("  - data_preparation.py: Data collection and preparation tools")
    print("  - configs/config.yaml: Full configuration options")

if __name__ == "__main__":
    main()
