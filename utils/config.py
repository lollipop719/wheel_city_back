"""
Configuration utilities for the accessibility detection project
"""

import yaml
import os
from typing import Dict, Any
from dataclasses import dataclass


@dataclass
class DataConfig:
    """Data configuration"""
    train_csv: str
    val_csv: str
    test_csv: str
    img_dir: str
    image_size: int
    batch_size: int
    num_workers: int
    pin_memory: bool


@dataclass
class ModelConfig:
    """Model configuration"""
    base_model: str
    num_threshold_classes: int
    num_entrance_classes: int
    num_door_classes: int
    dropout_rate: float
    pretrained: bool


@dataclass
class TrainingConfig:
    """Training configuration"""
    num_epochs: int
    learning_rate: float
    weight_decay: float
    optimizer: str
    scheduler: str
    scheduler_params: Dict[str, Any]


@dataclass
class LossConfig:
    """Loss configuration"""
    threshold_weight: float
    entrance_weight: float
    door_weight: float
    use_focal_loss: bool
    focal_alpha: float
    focal_gamma: float


@dataclass
class AugmentationConfig:
    """Data augmentation configuration"""
    horizontal_flip: float
    random_rotate90: float
    brightness_contrast: Dict[str, Any]
    hue_saturation: Dict[str, Any]
    gauss_noise: Dict[str, Any]


@dataclass
class PathsConfig:
    """Paths configuration"""
    save_dir: str
    log_dir: str
    results_dir: str


@dataclass
class LoggingConfig:
    """Logging configuration"""
    log_interval: int
    save_interval: int
    tensorboard: bool


@dataclass
class Config:
    """Main configuration class"""
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    loss: LossConfig
    augmentation: AugmentationConfig
    paths: PathsConfig
    device: str
    logging: LoggingConfig


def load_config(config_path: str) -> Config:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Config object
    """
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Ensure numeric values are properly converted
    if 'training' in config_dict:
        training_config = config_dict['training']
        if 'learning_rate' in training_config:
            training_config['learning_rate'] = float(training_config['learning_rate'])
        if 'weight_decay' in training_config:
            training_config['weight_decay'] = float(training_config['weight_decay'])
    
    return Config(
        data=DataConfig(**config_dict['data']),
        model=ModelConfig(**config_dict['model']),
        training=TrainingConfig(**config_dict['training']),
        loss=LossConfig(**config_dict['loss']),
        augmentation=AugmentationConfig(**config_dict['augmentation']),
        paths=PathsConfig(**config_dict['paths']),
        device=config_dict['device'],
        logging=LoggingConfig(**config_dict['logging'])
    )


def save_config(config: Config, save_path: str):
    """
    Save configuration to YAML file
    
    Args:
        config: Config object
        save_path: Path to save configuration
    """
    config_dict = {
        'data': config.data.__dict__,
        'model': config.model.__dict__,
        'training': config.training.__dict__,
        'loss': config.loss.__dict__,
        'augmentation': config.augmentation.__dict__,
        'paths': config.paths.__dict__,
        'device': config.device,
        'logging': config.logging.__dict__
    }
    
    with open(save_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, indent=2)


def get_device(device_config: str) -> str:
    """
    Get device string based on configuration
    
    Args:
        device_config: Device configuration ('auto', 'cuda', 'cpu')
        
    Returns:
        Device string
    """
    if device_config == 'auto':
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        return device_config


def create_directories(config: Config):
    """
    Create necessary directories based on configuration
    
    Args:
        config: Config object
    """
    directories = [
        config.paths.save_dir,
        config.paths.log_dir,
        config.paths.results_dir,
        os.path.dirname(config.data.train_csv),
        os.path.dirname(config.data.val_csv),
        os.path.dirname(config.data.test_csv),
        config.data.img_dir
    ]
    
    for directory in directories:
        if directory:
            os.makedirs(directory, exist_ok=True)
