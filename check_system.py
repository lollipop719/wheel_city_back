#!/usr/bin/env python3
"""
System Requirements Checker for Wheelchair Accessibility Detection
Checks if your system can run the project and provides recommendations
"""

import sys
import platform
import subprocess
import importlib
from pathlib import Path


def check_python_version():
    """Check Python version"""
    version = sys.version_info
    print(f"🐍 Python Version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("✅ Python version is compatible")
        return True
    else:
        print("❌ Python 3.8+ required")
        return False


def check_system_info():
    """Check system information"""
    print(f"💻 Operating System: {platform.system()} {platform.release()}")
    print(f"🏗️  Architecture: {platform.machine()}")
    print(f"🧠 CPU: {platform.processor()}")
    
    # Check available memory (Windows)
    try:
        import psutil
        memory = psutil.virtual_memory()
        print(f"💾 RAM: {memory.total // (1024**3)} GB (Available: {memory.available // (1024**3)} GB)")
        
        if memory.total // (1024**3) >= 8:
            print("✅ Sufficient RAM for training")
        else:
            print("⚠️  Consider 8GB+ RAM for better performance")
    except ImportError:
        print("💾 RAM: Unable to check (install psutil for details)")


def check_gpu():
    """Check GPU availability"""
    print("\n🎮 GPU Check:")
    
    try:
        import torch
        print(f"✅ PyTorch is installed: {torch.__version__}")
        
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            print(f"🚀 CUDA GPUs available: {gpu_count}")
            
            for i in range(gpu_count):
                gpu_name = torch.cuda.get_device_name(i)
                gpu_memory = torch.cuda.get_device_properties(i).total_memory // (1024**3)
                print(f"   GPU {i}: {gpu_name} ({gpu_memory} GB)")
            
            print("✅ GPU training recommended!")
            return True
        else:
            print("❌ No CUDA GPU detected")
            print("💡 CPU training is possible but slower")
            return False
            
    except ImportError:
        print("❌ PyTorch not installed")
        return False


def check_dependencies():
    """Check required dependencies"""
    print("\n📦 Dependencies Check:")
    
    required_packages = [
        'torch', 'torchvision', 'numpy', 'PIL', 'opencv-python',
        'matplotlib', 'seaborn', 'scikit-learn', 'pandas', 'tqdm',
        'tensorboard', 'albumentations', 'pyyaml'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'PIL':
                importlib.import_module('PIL')
            elif package == 'opencv-python':
                importlib.import_module('cv2')
            elif package == 'pyyaml':
                importlib.import_module('yaml')
            else:
                importlib.import_module(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing_packages.append(package)
    
    return missing_packages


def estimate_training_time():
    """Estimate training time based on system specs"""
    print("\n⏱️  Training Time Estimates:")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            print("🚀 With GPU (CUDA):")
            print("   - Sample data (100 images): ~5-10 minutes")
            print("   - Small dataset (1,000 images): ~30-60 minutes")
            print("   - Medium dataset (5,000 images): ~2-4 hours")
            print("   - Large dataset (10,000+ images): ~4-8 hours")
        else:
            print("💻 With CPU only:")
            print("   - Sample data (100 images): ~30-60 minutes")
            print("   - Small dataset (1,000 images): ~4-8 hours")
            print("   - Medium dataset (5,000 images): ~20-40 hours")
            print("   - Large dataset (10,000+ images): ~40-80 hours")
            
    except ImportError:
        print("❌ Cannot estimate (PyTorch not installed)")


def provide_recommendations():
    """Provide system-specific recommendations"""
    print("\n💡 Recommendations:")
    
    try:
        import torch
        
        if torch.cuda.is_available():
            print("✅ Your system is ready for GPU training!")
            print("   - Use default configuration")
            print("   - Training will be fast")
            print("   - Can handle large datasets")
        else:
            print("⚠️  CPU-only training recommendations:")
            print("   - Reduce batch size to 8 or 16")
            print("   - Use fewer epochs for testing")
            print("   - Consider using smaller model (ResNet18)")
            print("   - Start with sample data first")
            
    except ImportError:
        print("❌ Install PyTorch first")


def create_cpu_config():
    """Create CPU-optimized configuration"""
    cpu_config = """# CPU-Optimized Configuration for Wheelchair Accessibility Detection

# Data Configuration
data:
  train_csv: "data/train.csv"
  val_csv: "data/val.csv"
  test_csv: "data/test.csv"
  img_dir: "data/images"
  image_size: 224
  batch_size: 8          # Reduced for CPU
  num_workers: 2         # Reduced for CPU
  pin_memory: false      # Disabled for CPU

# Model Configuration
model:
  base_model: "resnet18"  # Smaller model for CPU
  num_threshold_classes: 3
  num_entrance_classes: 3
  num_door_classes: 2
  dropout_rate: 0.5
  pretrained: true

# Training Configuration
training:
  num_epochs: 20         # Reduced for testing
  learning_rate: 0.001
  weight_decay: 1e-4
  optimizer: "adam"
  scheduler: "cosine"
  scheduler_params:
    cosine:
      T_max: 20          # Match num_epochs
    step:
      step_size: 10
      gamma: 0.1
    plateau:
      patience: 5
      factor: 0.5

# Loss Configuration
loss:
  threshold_weight: 1.0
  entrance_weight: 1.0
  door_weight: 1.0
  use_focal_loss: false
  focal_alpha: 1.0
  focal_gamma: 2.0

# Data Augmentation (reduced for CPU)
augmentation:
  horizontal_flip: 0.5
  random_rotate90: 0.2   # Reduced
  brightness_contrast:
    brightness_limit: 0.1  # Reduced
    contrast_limit: 0.1    # Reduced
    p: 0.3                 # Reduced
  hue_saturation:
    hue_shift_limit: 10    # Reduced
    sat_shift_limit: 15    # Reduced
    val_shift_limit: 10    # Reduced
    p: 0.3                 # Reduced
  gauss_noise:
    var_limit: [5.0, 25.0]  # Reduced
    p: 0.2                   # Reduced

# Paths
paths:
  save_dir: "models"
  log_dir: "logs"
  results_dir: "results"

# Device
device: "cpu"             # Force CPU usage

# Logging
logging:
  log_interval: 5         # More frequent logging
  save_interval: 5        # More frequent saves
  tensorboard: true
"""
    
    with open('configs/config_cpu.yaml', 'w') as f:
        f.write(cpu_config)
    
    print("📝 Created CPU-optimized config: configs/config_cpu.yaml")


def main():
    print("🔍 System Requirements Check for Wheelchair Accessibility Detection")
    print("=" * 70)
    
    # Check Python version
    python_ok = check_python_version()
    
    # Check system info
    check_system_info()
    
    # Check GPU
    gpu_available = check_gpu()
    
    # Check dependencies
    missing = check_dependencies()
    
    # Estimate training time
    estimate_training_time()
    
    # Provide recommendations
    provide_recommendations()
    
    # Create CPU config if needed
    if not gpu_available:
        create_cpu_config()
    
    print("\n" + "=" * 70)
    print("📋 Summary:")
    
    if python_ok and not missing:
        if gpu_available:
            print("✅ Your system is ready for GPU training!")
            print("🚀 Run: python train.py --config configs/config.yaml")
        else:
            print("✅ Your system can run CPU training!")
            print("💻 Run: python train.py --config configs/config_cpu.yaml")
    else:
        print("❌ Some requirements missing:")
        if missing:
            print(f"   Install missing packages: pip install {' '.join(missing)}")
        if not python_ok:
            print("   Upgrade Python to 3.8+")
    
    print("\n🎯 Quick Start:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Create sample data: python create_sample_data.py")
    print("3. Start training: python train.py --config configs/config.yaml")


if __name__ == "__main__":
    main()
