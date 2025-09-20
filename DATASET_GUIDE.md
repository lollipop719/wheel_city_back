# Dataset Guide for Wheelchair Accessibility Detection

This guide provides detailed instructions on how to obtain and use datasets for training your wheelchair accessibility detection model.

## 🎯 **Recommended Datasets**

### **1. Image Dataset of Accessibility Barriers** ⭐ **PRIMARY RECOMMENDATION**
- **Source**: [Zenodo Record 6382090](https://zenodo.org/records/6382090)
- **Size**: 5,538 images
- **Content**: Public spaces with annotated accessibility barriers
- **Annotations**: Steps, stairs, ramps, grab bars with detailed attributes
- **Perfect for**: Threshold detection, entrance type classification

**How to download:**
```bash
python download_datasets.py --zenodo-id 6382090
```

### **2. Stairs and Doors Object Detection Dataset**
- **Source**: [Roboflow Universe](https://universe.roboflow.com/assistive-detection/stairs-and-doors)
- **Classes**: 'Upstairs', 'Downstairs', 'Door', 'Stair'
- **Format**: YOLO, COCO, CSV formats available
- **Perfect for**: Entrance type and door detection

**How to download:**
1. Visit the [Roboflow dataset page](https://universe.roboflow.com/assistive-detection/stairs-and-doors)
2. Sign up for a free Roboflow account
3. Download in YOLO format
4. Extract to your project directory

### **3. MobilityAids Dataset**
- **Source**: [Papers with Code](https://paperswithcode.com/dataset/mobilityaids)
- **Size**: 17,000+ RGB-D images
- **Content**: People with mobility aids in various settings
- **Classes**: Wheelchair users, crutches, walking frames
- **Perfect for**: Understanding accessibility contexts

## 🛠️ **Step-by-Step Dataset Setup**

### **Step 1: Download the Primary Dataset**

```bash
# Download the accessibility barriers dataset
python download_datasets.py --zenodo-id 6382090 --output-dir datasets
```

### **Step 2: Download Roboflow Dataset**

1. **Manual Download (Recommended):**
   - Go to [Roboflow Stairs and Doors Dataset](https://universe.roboflow.com/assistive-detection/stairs-and-doors)
   - Click "Download Dataset"
   - Choose "YOLO" format
   - Download and extract to `datasets/roboflow_stairs_doors/`

2. **Using the script:**
   ```bash
   python download_datasets.py --roboflow-url "https://universe.roboflow.com/assistive-detection/stairs-and-doors"
   ```

### **Step 3: Process and Combine Datasets**

```bash
# Process downloaded datasets
python data_preparation.py --annotations-file datasets/combined_annotations.csv --validate --split --analyze
```

## 📊 **Dataset Structure After Processing**

```
datasets/
├── accessibility_barriers/          # Zenodo dataset
│   ├── images/
│   ├── annotations/
│   └── metadata/
├── roboflow_stairs_doors/           # Roboflow dataset
│   ├── images/
│   ├── labels/
│   └── classes.txt
├── combined/                        # Combined dataset
│   ├── images/
│   ├── train.csv
│   ├── val.csv
│   ├── test.csv
│   └── data_summary.json
└── processed/                       # Final processed data
    ├── images/
    ├── train.csv
    ├── val.csv
    └── test.csv
```

## 🔄 **Data Processing Pipeline**

### **1. Raw Data → Processed Annotations**

The datasets come in different formats, so we need to convert them to our standard format:

```python
# Example: Convert YOLO format to our format
def convert_yolo_to_accessibility(yolo_annotations):
    """
    Convert YOLO format annotations to accessibility format
    """
    accessibility_annotations = []
    
    for annotation in yolo_annotations:
        class_name = annotation['class']
        
        # Map YOLO classes to accessibility categories
        if 'stairs' in class_name.lower():
            threshold = 2  # High threshold
            entrance = 2   # Stairs
            door = 0       # Manual (default)
        elif 'ramp' in class_name.lower():
            threshold = 0  # No threshold
            entrance = 1   # Ramp
            door = 0       # Manual (default)
        elif 'door' in class_name.lower():
            threshold = 0  # No threshold (default)
            entrance = 0   # Flat (default)
            door = 1 if 'auto' in class_name.lower() else 0
        
        accessibility_annotations.append({
            'file': annotation['filename'],
            'threshold': threshold,
            'entrance': entrance,
            'door': door,
            'source': 'yolo_converted'
        })
    
    return accessibility_annotations
```

### **2. Data Validation and Quality Control**

```bash
# Validate annotations
python data_preparation.py --annotations-file datasets/combined_annotations.csv --validate

# This will create:
# - valid_annotations.csv
# - invalid_annotations.csv (for manual review)
```

### **3. Train/Validation/Test Split**

```bash
# Split dataset
python data_preparation.py --annotations-file datasets/valid_annotations.csv --split

# This creates:
# - train.csv (70%)
# - val.csv (20%)
# - test.csv (10%)
```

## 📈 **Dataset Statistics and Analysis**

After processing, you'll get a data summary like this:

```json
{
  "total_samples": 5538,
  "train_samples": 3876,
  "val_samples": 1108,
  "test_samples": 554,
  "class_distribution": {
    "threshold": {
      "No Threshold": 2100,
      "Low Threshold": 1800,
      "High Threshold": 1638
    },
    "entrance": {
      "Flat": 2500,
      "Ramp": 1500,
      "Stairs": 1538
    },
    "door": {
      "Manual": 4000,
      "Automatic": 1538
    }
  }
}
```

## 🎯 **Labeling Guidelines for Manual Annotation**

If you need to manually label additional images:

### **Threshold Labeling:**
- **0 (No Threshold)**: Level entrance, no step
- **1 (Low Threshold)**: Small step ≤5cm
- **2 (High Threshold)**: Significant step >5cm

### **Entrance Type Labeling:**
- **0 (Flat)**: Level entrance
- **1 (Ramp)**: Inclined surface for wheelchair access
- **2 (Stairs)**: Steps that block wheelchair access

### **Door Type Labeling:**
- **0 (Manual)**: Requires manual operation
- **1 (Automatic)**: Opens automatically (sensor/button)

## 🚀 **Quick Start with Downloaded Datasets**

1. **Download datasets:**
   ```bash
   python download_datasets.py --zenodo-id 6382090
   ```

2. **Process and validate:**
   ```bash
   python data_preparation.py --annotations-file downloaded_datasets/combined_annotations.csv --validate --split
   ```

3. **Update config:**
   ```yaml
   # In configs/config.yaml
   data:
     train_csv: "downloaded_datasets/processed/train.csv"
     val_csv: "downloaded_datasets/processed/val.csv"
     test_csv: "downloaded_datasets/processed/test.csv"
     img_dir: "downloaded_datasets/processed/images"
   ```

4. **Start training:**
   ```bash
   python train.py --config configs/config.yaml
   ```

## 📚 **Additional Dataset Sources**

### **Google Street View API**
For collecting real-world building entrance images:

```python
# Example: Collect Street View images
import requests

def get_street_view_image(lat, lon, heading=0, pitch=0):
    """
    Get Street View image from Google API
    """
    api_key = "YOUR_API_KEY"
    url = f"https://maps.googleapis.com/maps/api/streetview"
    params = {
        'size': '640x640',
        'location': f"{lat},{lon}",
        'heading': heading,
        'pitch': pitch,
        'key': api_key
    }
    
    response = requests.get(url, params=params)
    return response.content
```

### **Open Images Dataset**
- **Source**: [Open Images Dataset](https://storage.googleapis.com/openimages/web/index.html)
- **Classes**: 'Stairs', 'Door' categories available
- **Size**: Millions of images
- **Usage**: Extract relevant images and manually label

### **ADE20K Scene Parsing**
- **Source**: [ADE20K Dataset](https://groups.csail.mit.edu/vision/datasets/ADE20K/)
- **Content**: Scene parsing with stairs/ramp labels
- **Usage**: Extract building entrance scenes

## 🔧 **Troubleshooting**

### **Common Issues:**

1. **Dataset format not recognized:**
   ```bash
   # Check dataset structure
   ls -la downloaded_datasets/
   # Manually convert format if needed
   ```

2. **Insufficient data for a class:**
   ```bash
   # Generate more samples with data augmentation
   python create_sample_data.py --num-samples 1000
   ```

3. **Poor model performance:**
   - Check class balance in data summary
   - Increase data augmentation
   - Try different model architectures

## 📞 **Support**

If you encounter issues with dataset processing:
1. Check the dataset format and structure
2. Review the error messages in the console
3. Use the sample data generator to test your pipeline
4. Refer to the main README.md for additional guidance

---

**Note**: Always check the license terms of each dataset before using them in your project. Some datasets may have restrictions on commercial use.
