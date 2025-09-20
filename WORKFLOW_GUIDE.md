# Complete Workflow Guide

This guide shows you exactly how to run the wheelchair accessibility detection system, starting with sample data and then moving to real data.

## 🎯 **Two-Phase Approach**

### **Phase 1: Sample Data (Start Here)**
- Quick test with synthetic data
- Verify everything works
- Learn the system
- **Time**: 30-60 minutes

### **Phase 2: Real Data (After Phase 1)**
- Use real-world datasets
- Better model performance
- Production-ready results
- **Time**: 2-8 hours

---

## 🚀 **Phase 1: Sample Data Workflow**

### **Step 1: Install Dependencies**
```bash
# Install PyTorch (CPU version - faster download)
py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
py -m pip install numpy pillow opencv-python matplotlib seaborn scikit-learn pandas tqdm tensorboard albumentations pyyaml
```

### **Step 2: Run Complete Sample Workflow**
```bash
# Run the automated workflow
py run_sample_workflow.py
```

**OR run manually:**
```bash
# 1. Create sample data
py create_sample_data.py --num-samples 50

# 2. Train with CPU-optimized settings
py train.py --config configs/config_cpu.yaml

# 3. Test inference
py inference.py --model models/best_model_epoch_20.pth --image data/images/sample_000_flat_manual.jpg --visualize
```

### **Expected Results:**
- ✅ 50 synthetic images created
- ✅ Model trained (20 epochs)
- ✅ Inference working
- ✅ Training plots generated

---

## 🌍 **Phase 2: Real Data Workflow**

### **Step 1: Download Real Datasets**
```bash
# Download accessibility barriers dataset
py download_datasets.py --zenodo-id 6382090
```

### **Step 2: Process Real Data**
```bash
# Process and validate the data
py data_preparation.py --annotations-file downloaded_datasets/combined_annotations.csv --validate --split
```

### **Step 3: Train with Real Data**
```bash
# Train with real data (use GPU config if you have GPU)
py train.py --config configs/config.yaml
```

### **Expected Results:**
- ✅ 5,000+ real images
- ✅ Properly labeled data
- ✅ Better model performance
- ✅ Production-ready model

---

## 📋 **Detailed Step-by-Step Instructions**

### **Phase 1: Sample Data (Recommended Start)**

#### **1.1 Install Dependencies**
```bash
# Check if you have the right Python version
py --version
# Should show Python 3.8+ (you have 3.10.0 ✅)

# Install PyTorch CPU version (faster download)
py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install other packages
py -m pip install numpy pillow opencv-python matplotlib seaborn scikit-learn pandas tqdm tensorboard albumentations pyyaml
```

#### **1.2 Create Sample Data**
```bash
# Create 50 sample images with synthetic accessibility features
py create_sample_data.py --num-samples 50

# This creates:
# - data/images/ (50 synthetic images)
# - data/train.csv (35 samples)
# - data/val.csv (10 samples) 
# - data/test.csv (5 samples)
# - data/data_summary.json (statistics)
```

#### **1.3 Train the Model**
```bash
# Train with CPU-optimized settings (20 epochs, batch size 8)
py train.py --config configs/config_cpu.yaml

# This creates:
# - models/best_model_epoch_X.pth (trained model)
# - logs/ (training logs)
# - results/ (training plots)
```

#### **1.4 Test Inference**
```bash
# Test on a sample image
py inference.py --model models/best_model_epoch_20.pth --image data/images/sample_000_flat_manual.jpg --visualize

# This shows:
# - Input image
# - Predictions for threshold, entrance, door
# - Confidence scores
```

#### **1.5 View Results**
```bash
# View training progress
tensorboard --logdir logs

# Check training plots
# Open results/training_history.png
# Open results/confusion_matrices.png
```

### **Phase 2: Real Data (After Phase 1 Success)**

#### **2.1 Download Real Datasets**
```bash
# Download the main accessibility dataset
py download_datasets.py --zenodo-id 6382090

# This downloads:
# - 5,538 real accessibility images
# - Annotations with detailed attributes
# - Multiple format support
```

#### **2.2 Process Real Data**
```bash
# Validate and process the downloaded data
py data_preparation.py --annotations-file downloaded_datasets/combined_annotations.csv --validate --split

# This creates:
# - Processed annotations in our format
# - Train/val/test splits
# - Data quality reports
```

#### **2.3 Train with Real Data**
```bash
# Train with real data (use default config for better performance)
py train.py --config configs/config.yaml

# This creates:
# - Better trained model
# - More accurate predictions
# - Production-ready results
```

#### **2.4 Evaluate Model**
```bash
# Comprehensive evaluation
py evaluate.py --model models/best_model_epoch_X.pth --test-csv data/test.csv --img-dir data/images

# This creates:
# - Detailed performance metrics
# - Confusion matrices
# - Classification reports
```

---

## 🎯 **Quick Commands Summary**

### **Sample Data (Start Here):**
```bash
py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
py -m pip install numpy pillow opencv-python matplotlib seaborn scikit-learn pandas tqdm tensorboard albumentations pyyaml
py run_sample_workflow.py
```

### **Real Data (After Sample Data):**
```bash
py download_datasets.py --zenodo-id 6382090
py data_preparation.py --annotations-file downloaded_datasets/combined_annotations.csv --validate --split
py train.py --config configs/config.yaml
```

---

## ⚠️ **Troubleshooting**

### **Common Issues:**

1. **"python not found"**
   - Use `py` instead of `python` on Windows
   - Or install Python from python.org

2. **"torch not installed"**
   - Run the pip install commands above
   - Use CPU version for faster download

3. **"CUDA not available"**
   - This is normal for CPU training
   - Use `configs/config_cpu.yaml`

4. **"Out of memory"**
   - Reduce batch size in config
   - Use smaller model (ResNet18)

5. **"No images found"**
   - Check if sample data was created
   - Run `py create_sample_data.py --num-samples 50`

### **Getting Help:**
- Check the console output for error messages
- Look at the generated log files
- Use the sample data first to test everything

---

## 🎉 **Success Indicators**

### **Phase 1 Success:**
- ✅ Sample images created in `data/images/`
- ✅ Model trained and saved in `models/`
- ✅ Inference working with predictions
- ✅ Training plots generated

### **Phase 2 Success:**
- ✅ Real dataset downloaded and processed
- ✅ Model trained on real data
- ✅ High accuracy on test set
- ✅ Ready for production use

---

**Start with Phase 1 (sample data) to make sure everything works, then move to Phase 2 (real data) for the full experience!**
