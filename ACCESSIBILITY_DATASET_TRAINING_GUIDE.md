# 🚀 Complete Training Guide: Accessibility Barriers Dataset

This guide will walk you through training the wheelchair accessibility detection model using the real-world accessibility barriers dataset from [Zenodo](https://zenodo.org/records/6382090).

## 📊 Dataset Overview

The **Image Dataset of Accessibility Barriers** contains:
- **5,538 images** of public spaces
- **3,564 step annotations** (with height estimates: <3cm, 3-7cm, >7cm)
- **1,492 stair annotations** (with step count)
- **143 ramp annotations** (with width estimates: <50cm, 50-100cm, >100cm)
- **922 grab bar annotations** (handrails for stairs/ramps)

**Dataset Format**: CVAT XML format with bounding box annotations
**License**: Creative Commons Attribution 4.0 International

## 🛠️ Step-by-Step Training Process

### Step 1: Download and Prepare the Dataset

#### 1.1 Download the Dataset
```bash
# Create a datasets directory
mkdir datasets
cd datasets

# Download the dataset (8.0 GB)
# Go to: https://zenodo.org/records/6382090
# Click "Download" on wm_barriers_data.zip
# Or use wget/curl if available:
# wget https://zenodo.org/records/6382090/files/wm_barriers_data.zip
```

#### 1.2 Extract and Explore
```bash
# Extract the dataset
unzip wm_barriers_data.zip

# Explore the structure
ls -la wm_barriers_data/
```

The dataset contains:
- `images/` - All 5,538 images
- `annotations.xml` - CVAT XML format annotations
- `annotations/` - Individual annotation files

### Step 2: Convert Dataset to Framework Format

#### 2.1 Create Data Conversion Script
Create `convert_accessibility_dataset.py`:

```python
#!/usr/bin/env python3
"""
Convert Accessibility Barriers Dataset to Framework Format
Converts CVAT XML annotations to CSV format for training
"""

import xml.etree.ElementTree as ET
import pandas as pd
import os
from pathlib import Path
import json
from collections import defaultdict

def parse_cvat_xml(xml_file):
    """Parse CVAT XML file and extract annotations"""
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    annotations = []
    
    for image in root.findall('image'):
        image_name = image.get('name')
        image_width = int(image.get('width'))
        image_height = int(image.get('height'))
        
        # Initialize labels for this image
        image_labels = {
            'file': image_name,
            'has_steps': 0,
            'has_stairs': 0,
            'has_ramp': 0,
            'has_grab_bars': 0,
            'step_count': 0,
            'stair_count': 0,
            'ramp_count': 0,
            'grab_bar_count': 0,
            'max_step_height': 0,  # 0: <3cm, 1: 3-7cm, 2: >7cm
            'max_ramp_width': 0,   # 0: <50cm, 1: 50-100cm, 2: >100cm
            'description': ''
        }
        
        # Parse bounding boxes
        for box in image.findall('box'):
            label = box.get('label')
            
            if label == 'step':
                image_labels['has_steps'] = 1
                image_labels['step_count'] += 1
                
                # Get step height attribute
                height_attr = box.find('attribute[@name="height"]')
                if height_attr is not None:
                    height_val = height_attr.text
                    if height_val == 'less than 3cm':
                        image_labels['max_step_height'] = max(image_labels['max_step_height'], 0)
                    elif height_val == '3cm to 7cm':
                        image_labels['max_step_height'] = max(image_labels['max_step_height'], 1)
                    elif height_val == 'more than 7cm':
                        image_labels['max_step_height'] = max(image_labels['max_step_height'], 2)
            
            elif label == 'stair':
                image_labels['has_stairs'] = 1
                image_labels['stair_count'] += 1
            
            elif label == 'ramp':
                image_labels['has_ramp'] = 1
                image_labels['ramp_count'] += 1
                
                # Get ramp width attribute
                width_attr = box.find('attribute[@name="width"]')
                if width_attr is not None:
                    width_val = width_attr.text
                    if width_val == 'less than 50cm':
                        image_labels['max_ramp_width'] = max(image_labels['max_ramp_width'], 0)
                    elif width_val == '50cm to 100cm':
                        image_labels['max_ramp_width'] = max(image_labels['max_ramp_width'], 1)
                    elif width_val == 'more than 100cm':
                        image_labels['max_ramp_width'] = max(image_labels['max_ramp_width'], 2)
            
            elif label == 'grab_bar':
                image_labels['has_grab_bars'] = 1
                image_labels['grab_bar_count'] += 1
        
        # Create description
        desc_parts = []
        if image_labels['has_steps']:
            desc_parts.append(f"steps({image_labels['step_count']})")
        if image_labels['has_stairs']:
            desc_parts.append(f"stairs({image_labels['stair_count']})")
        if image_labels['has_ramp']:
            desc_parts.append(f"ramp({image_labels['ramp_count']})")
        if image_labels['has_grab_bars']:
            desc_parts.append(f"grab_bars({image_labels['grab_bar_count']})")
        
        image_labels['description'] = '_'.join(desc_parts) if desc_parts else 'none'
        
        annotations.append(image_labels)
    
    return annotations

def convert_to_framework_format(annotations):
    """Convert annotations to framework format"""
    framework_data = []
    
    for ann in annotations:
        # Map to framework labels
        # Threshold: 0=none, 1=low, 2=high
        if ann['has_steps']:
            threshold = ann['max_step_height'] + 1  # 1, 2, or 3 -> 1, 2, or 3
        else:
            threshold = 0
        
        # Entrance: 0=flat, 1=ramp, 2=stairs
        if ann['has_stairs']:
            entrance = 2
        elif ann['has_ramp']:
            entrance = 1
        else:
            entrance = 0
        
        # Door: 0=manual, 1=automatic (we don't have this info, so default to manual)
        door = 0
        
        framework_data.append({
            'file': ann['file'],
            'threshold': threshold,
            'entrance': entrance,
            'door': door,
            'description': ann['description']
        })
    
    return framework_data

def main():
    print("🔄 Converting Accessibility Barriers Dataset...")
    
    # Paths
    dataset_dir = Path("datasets/wm_barriers_data")
    xml_file = dataset_dir / "annotations.xml"
    output_dir = Path("data")
    
    if not xml_file.exists():
        print(f"❌ XML file not found: {xml_file}")
        print("Please download and extract the dataset first.")
        return
    
    # Parse XML
    print("📖 Parsing CVAT XML annotations...")
    annotations = parse_cvat_xml(xml_file)
    print(f"✅ Found {len(annotations)} images")
    
    # Convert to framework format
    print("🔄 Converting to framework format...")
    framework_data = convert_to_framework_format(annotations)
    
    # Create DataFrame
    df = pd.DataFrame(framework_data)
    
    # Create output directory
    output_dir.mkdir(exist_ok=True)
    
    # Copy images to data/images
    images_dir = output_dir / "images"
    images_dir.mkdir(exist_ok=True)
    
    print("📁 Copying images...")
    source_images_dir = dataset_dir / "images"
    for i, row in df.iterrows():
        src = source_images_dir / row['file']
        dst = images_dir / row['file']
        if src.exists():
            import shutil
            shutil.copy2(src, dst)
    
    # Split data
    print("📊 Splitting dataset...")
    from sklearn.model_selection import train_test_split
    
    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=42, stratify=df['threshold'])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df['threshold'])
    
    # Save splits
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    
    # Create data summary
    summary = {
        'total_images': len(df),
        'train_images': len(train_df),
        'val_images': len(val_df),
        'test_images': len(test_df),
        'threshold_distribution': df['threshold'].value_counts().to_dict(),
        'entrance_distribution': df['entrance'].value_counts().to_dict(),
        'door_distribution': df['door'].value_counts().to_dict(),
        'label_mapping': {
            'threshold': {0: 'none', 1: 'low', 2: 'high'},
            'entrance': {0: 'flat', 1: 'ramp', 2: 'stairs'},
            'door': {0: 'manual', 1: 'automatic'}
        }
    }
    
    with open(output_dir / "data_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("✅ Dataset conversion complete!")
    print(f"📁 Output directory: {output_dir}")
    print(f"📊 Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"📈 Threshold distribution: {summary['threshold_distribution']}")
    print(f"📈 Entrance distribution: {summary['entrance_distribution']}")

if __name__ == "__main__":
    main()
```

#### 2.2 Run the Conversion
```bash
# Run the conversion script
py convert_accessibility_dataset.py
```

### Step 3: Configure Training for Real Dataset

#### 3.1 Create Real Dataset Configuration
Create `configs/config_accessibility.yaml`:

```yaml
# Configuration for Accessibility Barriers Dataset Training

# Data Configuration
data:
  train_csv: "data/train.csv"
  val_csv: "data/val.csv"
  test_csv: "data/test.csv"
  img_dir: "data/images"
  image_size: 224
  batch_size: 16          # Adjust based on your GPU memory
  num_workers: 4
  pin_memory: true

# Model Configuration
model:
  base_model: "resnet50"  # Use larger model for real data
  num_threshold_classes: 4  # 0=none, 1=low, 2=medium, 3=high
  num_entrance_classes: 3
  num_door_classes: 2
  dropout_rate: 0.5
  pretrained: true

# Training Configuration
training:
  num_epochs: 100
  learning_rate: 0.0001   # Lower learning rate for real data
  weight_decay: 1e-4
  optimizer: "adam"
  scheduler: "cosine"
  scheduler_params:
    cosine:
      T_max: 100

# Loss Configuration (adjust weights based on class imbalance)
loss:
  threshold_weight: 1.0
  entrance_weight: 1.0
  door_weight: 0.5        # Lower weight since we don't have door labels
  use_focal_loss: true    # Use focal loss for imbalanced classes
  focal_alpha: 1.0
  focal_gamma: 2.0

# Data Augmentation (more aggressive for real data)
augmentation:
  horizontal_flip: 0.5
  random_rotate90: 0.3
  brightness_contrast:
    brightness_limit: 0.3
    contrast_limit: 0.3
    p: 0.7
  hue_saturation:
    hue_shift_limit: 30
    sat_shift_limit: 40
    val_shift_limit: 30
    p: 0.7
  gauss_noise:
    var_limit: [10.0, 50.0]
    p: 0.5
  blur:
    blur_limit: 3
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
```

### Step 4: Train the Model

#### 4.1 Start Training
```bash
# Train with the accessibility dataset
py train.py --config configs/config_accessibility.yaml

# Monitor training with TensorBoard
tensorboard --logdir logs
```

#### 4.2 Training Tips
- **Monitor class imbalance**: Check if certain classes are underrepresented
- **Adjust loss weights**: If some tasks are harder, increase their weights
- **Use early stopping**: Stop if validation loss doesn't improve
- **Save checkpoints**: Resume training if interrupted

### Step 5: Evaluate and Test

#### 5.1 Evaluate the Model
```bash
# Evaluate on test set
py evaluate.py --model models/best_model_epoch_100.pth --test-csv data/test.csv --img-dir data/images
```

#### 5.2 Test Inference
```bash
# Test on sample images
py inference.py --model models/best_model_epoch_100.pth --image data/images/sample.jpg --visualize

# Batch inference on directory
py inference.py --model models/best_model_epoch_100.pth --directory test_images/ --output predictions.json
```

## 🎯 Expected Results

With the accessibility barriers dataset, you should expect:

### Performance Metrics
- **Threshold Detection**: 70-85% accuracy (challenging due to height estimation)
- **Entrance Type**: 80-90% accuracy (stairs vs ramps vs flat)
- **Door Type**: Lower accuracy (limited door information in dataset)

### Key Challenges
1. **Class Imbalance**: More stairs than ramps, more manual doors than automatic
2. **Height Estimation**: Subjective step height annotations
3. **Missing Door Labels**: Dataset doesn't include door type information
4. **Real-world Variability**: Lighting, angles, and image quality vary

## 🔧 Advanced Training Strategies

### 1. Handle Class Imbalance
```python
# In your training script, add class weights
from sklearn.utils.class_weight import compute_class_weight

# Compute class weights for each task
threshold_weights = compute_class_weight('balanced', 
                                       classes=np.unique(train_df['threshold']),
                                       y=train_df['threshold'])
```

### 2. Data Augmentation for Accessibility
```python
# Add accessibility-specific augmentations
import albumentations as A

accessibility_transforms = A.Compose([
    A.Resize(256, 256),
    A.RandomCrop(224, 224),
    A.HorizontalFlip(p=0.5),
    A.RandomRotate90(p=0.3),
    A.RandomBrightnessContrast(p=0.7),
    A.HueSaturationValue(p=0.7),
    A.GaussNoise(p=0.5),
    A.Blur(blur_limit=3, p=0.3),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    A.pytorch.ToTensorV2()
])
```

### 3. Multi-Task Learning Optimization
```python
# Adjust loss weights based on task difficulty
loss_weights = {
    'threshold': 1.0,    # Most important for accessibility
    'entrance': 1.0,     # Important for navigation
    'door': 0.3          # Less important (limited data)
}
```

## 📊 Dataset Analysis

### Before Training, Analyze Your Data:
```python
import pandas as pd
import matplotlib.pyplot as plt

# Load and analyze the dataset
df = pd.read_csv('data/train.csv')

# Check class distributions
print("Threshold distribution:")
print(df['threshold'].value_counts())

print("\nEntrance distribution:")
print(df['entrance'].value_counts())

print("\nDoor distribution:")
print(df['door'].value_counts())

# Visualize distributions
df['threshold'].value_counts().plot(kind='bar')
plt.title('Threshold Class Distribution')
plt.show()
```

## 🚀 Production Deployment

### 1. Model Optimization
```bash
# Convert to ONNX for faster inference
py -c "
import torch
from src.model import create_model
model = create_model('resnet50', 4, 3, 2)
model.load_state_dict(torch.load('models/best_model.pth'))
model.eval()
torch.onnx.export(model, torch.randn(1, 3, 224, 224), 'accessibility_model.onnx')
"
```

### 2. Create API Endpoint
```python
# Create Flask API for accessibility detection
from flask import Flask, request, jsonify
from inference import AccessibilityPredictor

app = Flask(__name__)
predictor = AccessibilityPredictor('models/best_model.pth')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    image = request.files['image']
    result = predictor.predict_single(image)
    
    return jsonify({
        'threshold': result['threshold']['prediction'],
        'entrance': result['entrance']['prediction'],
        'door': result['door']['prediction'],
        'confidence': {
            'threshold': result['threshold']['confidence'],
            'entrance': result['entrance']['confidence'],
            'door': result['door']['confidence']
        }
    })

if __name__ == '__main__':
    app.run(debug=True)
```

## 📝 Troubleshooting

### Common Issues:

1. **Out of Memory**: Reduce batch size to 8 or 4
2. **Slow Training**: Use GPU or reduce image size to 192x192
3. **Poor Performance**: Check class imbalance and adjust loss weights
4. **Convergence Issues**: Lower learning rate or use different scheduler

### Performance Monitoring:
```bash
# Monitor GPU usage
nvidia-smi

# Monitor training progress
tensorboard --logdir logs

# Check model size
ls -lh models/
```

## 🎉 Success Metrics

Your model is successful when:
- ✅ Threshold detection accuracy > 75%
- ✅ Entrance type accuracy > 80%
- ✅ Model generalizes to new images
- ✅ Inference time < 1 second per image
- ✅ Model size < 100MB

## 📚 Additional Resources

- [Original Dataset Paper](https://zenodo.org/records/6382090)
- [CVAT Annotation Format](https://opencv.github.io/cvat/docs/manual/advanced/formats/format-cvat/)
- [Multi-task Learning Guide](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
- [Accessibility Guidelines](https://www.w3.org/WAI/WCAG21/quickref/)

---

**Good luck with your training! 🚀**

Remember: This model is designed to assist in accessibility assessment but should not be the sole determinant of accessibility. Always verify results with on-site inspection when possible.
