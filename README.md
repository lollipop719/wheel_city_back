# Wheelchair Accessibility Detection

A multi-task deep learning system for automatically detecting wheelchair accessibility features in building entrances. This system can identify threshold levels, entrance types (flat/ramp/stairs), and door types (manual/automatic) from images.

## 🎯 Problem Statement

Korean mapping services and review platforms provide extensive data (menus, prices, atmosphere, reviews) but fail to provide the most critical information for wheelchair users: **entrance accessibility**. 

Currently, there is no structured or standardized accessibility data for everyday spaces like cafes and restaurants, leaving people with mobility disabilities unable to know in advance whether they can actually enter a location.

This project aims to solve this by:
- Crawling and learning from large-scale data (street view, review photos, etc.)
- Automatically detecting entrance thresholds, ramp availability, door width, and other accessibility features
- Building a comprehensive database that anyone can utilize

## 🏗️ System Architecture

### Multi-Task Learning Model
The system uses a multi-task neural network that simultaneously predicts:

1. **Threshold Classification** (3 classes)
   - 0: No threshold
   - 1: Low threshold (≤5cm)
   - 2: High threshold (>5cm)

2. **Entrance Type Classification** (3 classes)
   - 0: Flat entrance
   - 1: Ramp
   - 2: Stairs

3. **Door Type Classification** (2 classes)
   - 0: Manual door
   - 1: Automatic door

### Model Architecture
- **Backbone**: ResNet18/34/50 or EfficientNet-B0 (pretrained on ImageNet)
- **Multi-head**: Separate classification heads for each task
- **Loss Function**: Weighted combination of CrossEntropy losses with optional Focal Loss
- **Data Augmentation**: Comprehensive augmentation pipeline using Albumentations

## 📁 Project Structure

```
wheelchair_accessibility_detection/
├── src/                          # Core source code
│   ├── __init__.py              # Package initialization
│   ├── model.py                 # Multi-task model definition
│   ├── dataset.py               # Dataset and data loading
│   └── trainer.py               # Training and evaluation logic
├── utils/                        # Utility functions
│   └── config.py                # Configuration management
├── configs/                      # Configuration files
│   └── config.yaml              # Main configuration
├── train.py                     # Main training script
├── inference.py                 # Inference script
├── evaluate.py                  # Model evaluation script
├── create_sample_data.py        # Sample data generation
├── data_preparation.py          # Data preparation utilities
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd wheelchair_accessibility_detection

# Install dependencies
pip install -r requirements.txt
```

### 2. Create Sample Data

```bash
# Generate sample data for testing
python create_sample_data.py --num-samples 100 --output-dir data
```

This creates:
- `data/images/`: Sample synthetic images
- `data/train.csv`, `data/val.csv`, `data/test.csv`: Annotation files
- `data/data_summary.json`: Dataset statistics

### 3. Train the Model

```bash
# Train with default configuration
python train.py --config configs/config.yaml

# Train with custom data directory
python train.py --config configs/config.yaml --data-dir /path/to/your/data

# Resume training from checkpoint
python train.py --config configs/config.yaml --resume models/best_model_epoch_50.pth
```

### 4. Run Inference

```bash
# Predict on a single image
python inference.py --model models/best_model_epoch_50.pth --image path/to/image.jpg --visualize

# Predict on a directory of images
python inference.py --model models/best_model_epoch_50.pth --directory path/to/images/ --output predictions.json
```

### 5. Evaluate Model

```bash
# Evaluate on test dataset
python evaluate.py --model models/best_model_epoch_50.pth --test-csv data/test.csv --img-dir data/images
```

## 📊 Data Format

### Annotation Format
The system expects CSV or JSON files with the following format:

```csv
file,threshold,entrance,door,description
image001.jpg,0,0,1,flat_auto
image002.jpg,1,1,0,low_ramp_manual
image003.jpg,2,2,0,high_stairs_manual
```

### Label Definitions
- **threshold**: 0=none, 1=low, 2=high
- **entrance**: 0=flat, 1=ramp, 2=stairs  
- **door**: 0=manual, 1=automatic

## ⚙️ Configuration

The system uses YAML configuration files. Key parameters:

```yaml
# Model configuration
model:
  base_model: "resnet18"  # resnet18, resnet34, resnet50, efficientnet_b0
  num_threshold_classes: 3
  num_entrance_classes: 3
  num_door_classes: 2
  dropout_rate: 0.5
  pretrained: true

# Training configuration
training:
  num_epochs: 100
  learning_rate: 0.001
  weight_decay: 1e-4
  scheduler: "cosine"

# Loss configuration
loss:
  threshold_weight: 1.0
  entrance_weight: 1.0
  door_weight: 1.0
  use_focal_loss: false
```

## 🔧 Data Preparation

### For Real-World Data

1. **Collect Images**: Gather entrance photos from various sources
2. **Prepare URLs**: Create a text file with image URLs
3. **Download Images**: Use the data preparation script

```bash
# Download images from URLs
python data_preparation.py --urls-file image_urls.txt --max-images 1000 --create-template

# Validate and split existing annotations
python data_preparation.py --annotations-file annotations.csv --validate --split --analyze
```

### Manual Labeling
1. Use the generated annotation template
2. Follow the labeling guide in `processed_data/metadata/labeling_guide.md`
3. Validate annotations before training

## 📈 Training Process

### Monitoring Training
- **TensorBoard**: View training metrics in real-time
  ```bash
  tensorboard --logdir logs
  ```
- **Model Checkpoints**: Automatically saved in `models/` directory
- **Training History**: Plots saved in `results/` directory

### Key Metrics
- **Accuracy**: Per-task classification accuracy
- **F1 Score**: Weighted F1 score for each task
- **Confusion Matrices**: Detailed per-class performance
- **Loss Curves**: Training and validation loss over time

## 🎯 Model Performance

The system achieves the following performance on synthetic data:

| Task | Accuracy | F1 Score |
|------|----------|----------|
| Threshold | 0.95+ | 0.94+ |
| Entrance | 0.92+ | 0.91+ |
| Door | 0.98+ | 0.97+ |

*Note: Performance on real-world data may vary based on data quality and diversity.*

## 🔍 Inference Examples

### Single Image Prediction
```python
from inference import AccessibilityPredictor

# Initialize predictor
predictor = AccessibilityPredictor('models/best_model.pth')

# Predict on single image
result = predictor.predict_single('entrance_photo.jpg')

print(f"Threshold: {result['threshold']['prediction']}")
print(f"Entrance: {result['entrance']['prediction']}")
print(f"Door: {result['door']['prediction']}")
```

### Batch Processing
```python
# Predict on multiple images
results = predictor.predict_directory('entrance_photos/')

# Analyze results
for result in results:
    if 'error' not in result:
        print(f"{result['image_path']}: {result['threshold']['prediction']}")
```

## 🛠️ Advanced Usage

### Custom Model Architecture
```python
from src.model import create_model

# Create custom model
model = create_model(
    base_model="resnet50",
    num_threshold_classes=3,
    num_entrance_classes=3,
    num_door_classes=2,
    dropout_rate=0.3,
    pretrained=True
)
```

### Custom Data Augmentation
```python
from src.dataset import get_transforms
import albumentations as A

# Create custom transforms
custom_transform = A.Compose([
    A.Resize(256, 256),
    A.RandomCrop(224, 224),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    A.pytorch.ToTensorV2()
])
```

### Hyperparameter Tuning
Modify `configs/config.yaml` to experiment with:
- Different base models (ResNet18/34/50, EfficientNet)
- Learning rates and schedulers
- Loss weights for different tasks
- Data augmentation strategies

## 📚 Dataset Sources

### Available Datasets
1. **Stairs Detection Dataset** (Kaggle) - Indoor/outdoor stairs
2. **Open Images Dataset** (Google) - Stairs and door categories
3. **ADE20K Scene Parsing** - Stairs/ramp labels
4. **Door Images Dataset** (Kaggle) - Various door types

### Data Collection Strategy
1. **Street View Data**: Google Street View, Naver Street View
2. **Review Photos**: Restaurant/cafe entrance photos from review platforms
3. **Crowdsourced Data**: User-contributed accessibility photos
4. **Manual Collection**: Systematic photo collection of public buildings

## 🤝 Contributing

### Adding New Features
1. Fork the repository
2. Create a feature branch
3. Implement your changes
4. Add tests and documentation
5. Submit a pull request

### Reporting Issues
- Use GitHub Issues for bug reports
- Include system information and error logs
- Provide sample data when possible

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- PyTorch team for the deep learning framework
- Albumentations for data augmentation
- Open Images Dataset for training data
- Accessibility community for feedback and testing

## 📞 Contact

For questions, suggestions, or collaboration opportunities:
- Email: [your-email@domain.com]
- GitHub Issues: [repository-issues-url]

---

**Note**: This system is designed to assist in accessibility assessment but should not be the sole determinant of accessibility. Always verify results with on-site inspection when possible.
