#!/usr/bin/env python3
"""
Complete Sample Workflow Script
Runs the entire sample data workflow step by step
"""

import os
import sys
import subprocess
import time
from pathlib import Path


def run_step(step_num, description, command, required_files=None):
    """Run a step and check if it succeeded"""
    print(f"\n{'='*60}")
    print(f"STEP {step_num}: {description}")
    print(f"{'='*60}")
    print(f"Running: {command}")
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✅ Success!")
        
        # Check if required files were created
        if required_files:
            for file_path in required_files:
                if os.path.exists(file_path):
                    print(f"✅ Created: {file_path}")
                else:
                    print(f"⚠️  Expected file not found: {file_path}")
        
        return True
    except subprocess.CalledProcessError as e:
        print("❌ Error!")
        print("Error output:", e.stderr)
        return False


def check_dependencies():
    """Check if required packages are installed"""
    print("🔍 Checking dependencies...")
    
    required_packages = ['torch', 'numpy', 'PIL', 'cv2', 'matplotlib', 'pandas', 'sklearn', 'albumentations', 'yaml']
    missing = []
    
    for package in required_packages:
        try:
            if package == 'PIL':
                import PIL
            elif package == 'cv2':
                import cv2
            elif package == 'sklearn':
                import sklearn
            else:
                __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Please install them first:")
        print("py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu")
        print("py -m pip install numpy pillow opencv-python matplotlib seaborn scikit-learn pandas tqdm tensorboard albumentations pyyaml")
        return False
    
    return True


def main():
    print("🚀 Wheelchair Accessibility Detection - Sample Workflow")
    print("This will run the complete sample data workflow")
    
    # Check dependencies first
    if not check_dependencies():
        print("\n❌ Please install dependencies first, then run this script again.")
        return
    
    print("\n✅ All dependencies are installed!")
    
    # Step 1: Create sample data
    success = run_step(
        1, 
        "Creating Sample Data (50 images)",
        "py create_sample_data.py --num-samples 50",
        ["data/images", "data/train.csv", "data/val.csv", "data/test.csv"]
    )
    
    if not success:
        print("❌ Failed to create sample data. Stopping.")
        return
    
    # Step 2: Train the model
    success = run_step(
        2,
        "Training Model with CPU-optimized settings",
        "py train.py --config configs/config_cpu.yaml",
        ["models/best_model_epoch_20.pth", "logs", "results"]
    )
    
    if not success:
        print("❌ Training failed. Check the logs for errors.")
        return
    
    # Step 3: Test inference
    # Find a sample image
    sample_images = list(Path("data/images").glob("*.jpg"))
    if sample_images:
        sample_image = str(sample_images[0])
        
        success = run_step(
            3,
            "Testing Inference",
            f"py inference.py --model models/best_model_epoch_20.pth --image {sample_image} --visualize",
            []
        )
        
        if success:
            print("\n🎉 Sample workflow completed successfully!")
            print("\n📁 Generated files:")
            print("  - data/images/: Sample images")
            print("  - data/*.csv: Annotation files")
            print("  - models/: Trained model")
            print("  - logs/: Training logs")
            print("  - results/: Training plots")
            
            print("\n🔍 Next steps:")
            print("1. Check the training plots in results/")
            print("2. View training logs: tensorboard --logdir logs")
            print("3. Try inference on more images")
            print("4. When ready, move to real data workflow")
        else:
            print("❌ Inference test failed.")
    else:
        print("❌ No sample images found for inference test.")
    
    print("\n" + "="*60)
    print("Workflow completed!")


if __name__ == "__main__":
    main()
