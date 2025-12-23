"""
Configuration file for Industrial Defect Segmentation
Contains all hyperparameters and settings for reproducible experiments
"""

import torch
import os

class Config:
    """Base configuration class"""
    
    # Project paths
    ROOT_DIR = os.getcwd()
    DATA_DIR = os.path.join(ROOT_DIR, 'datasets')
    RESULTS_DIR = os.path.join(ROOT_DIR, 'results')
    CHECKPOINT_DIR = os.path.join(RESULTS_DIR, 'checkpoints')
    LOG_DIR = os.path.join(ROOT_DIR, 'logs')
    
    # Dataset settings
    DATASET_NAME = 'KolektorSDD'  # Options: 'KolektorSDD', 'NEU-DET'
    IMG_SIZE = (512, 512)  # (height, width)
    NUM_CLASSES = 2  # Binary segmentation: background + defect
    TRAIN_RATIO = 0.8  # Train/test split ratio for KolektorSDD
    
    # Training hyperparameters
    BATCH_SIZE = 8
    NUM_EPOCHS = 150
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    
    # Optimizer settings
    OPTIMIZER = 'AdamW'  # Options: 'Adam', 'AdamW', 'SGD'
    MOMENTUM = 0.9  # For SGD
    
    # Learning rate scheduler
    LR_SCHEDULER = 'CosineAnnealing'  # Options: 'CosineAnnealing', 'StepLR', 'ReduceLROnPlateau'
    LR_STEP_SIZE = 30  # For StepLR
    LR_GAMMA = 0.1  # For StepLR
    
    # Data augmentation
    USE_AUGMENTATION = True
    HORIZONTAL_FLIP_PROB = 0.5
    VERTICAL_FLIP_PROB = 0.5
    ROTATION_DEGREES = 15
    BRIGHTNESS_CONTRAST = 0.2
    
    # Model architecture
    TEACHER_MODEL = 'DeepLabV3Plus'  # Options: 'DeepLabV3Plus', 'SegFormerB2'
    TEACHER_BACKBONE = 'resnet50'
    STUDENT_MODEL = 'UNet'  # Options: 'UNet', 'MobileNetV3UNet', 'SegFormerB0'
    STUDENT_BACKBONE = 'mobilenetv2'
    
    # Knowledge Distillation settings
    USE_DISTILLATION = True
    TEMPERATURE = 4.0
    ALPHA = 0.5  # Weight for segmentation loss
    BETA = 0.5   # Weight for distillation loss
    GAMMA = 0.3  # Weight for edge loss
    
    # Edge-aware enhancement
    USE_EDGE_LOSS = True
    EDGE_DETECTION_METHOD = 'canny'  # Options: 'canny', 'sobel'
    
    # Loss functions
    SEG_LOSS = 'DiceBCE'  # Options: 'DiceBCE', 'FocalLoss', 'CE'
    
    # Device settings
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 4
    PIN_MEMORY = True
    
    # Evaluation metrics
    METRICS = ['mIoU', 'Dice', 'Precision', 'Recall', 'F1']
    
    # Reproducibility
    SEED = 42
    
    # Early stopping
    USE_EARLY_STOPPING = True
    PATIENCE = 20
    
    # Checkpoint saving
    SAVE_BEST_ONLY = True
    SAVE_FREQUENCY = 10  # Save every N epochs
    
    # Experiment tracking
    EXPERIMENT_NAME = 'baseline'  # Will be modified for different experiments
    USE_WANDB = False  # Set to True if using Weights & Biases
    WANDB_PROJECT = 'industrial-defect-segmentation'
    
    @classmethod
    def display(cls):
        """Display all configuration settings"""
        print("=" * 70)
        print("CONFIGURATION SETTINGS")
        print("=" * 70)
        for key, value in cls.__dict__.items():
            if not key.startswith('_') and not callable(value):
                print(f"{key:30s}: {value}")
        print("=" * 70)


class TeacherConfig(Config):
    """Configuration for teacher model training"""
    EXPERIMENT_NAME = 'teacher_baseline'
    NUM_EPOCHS = 200
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4


class StudentConfig(Config):
    """Configuration for student model training (no distillation)"""
    EXPERIMENT_NAME = 'student_baseline'
    NUM_EPOCHS = 150
    BATCH_SIZE = 16
    LEARNING_RATE = 1e-4
    USE_DISTILLATION = False
    USE_EDGE_LOSS = False


class DistillationConfig(Config):
    """Configuration for knowledge distillation"""
    EXPERIMENT_NAME = 'student_distilled'
    NUM_EPOCHS = 150
    BATCH_SIZE = 12
    LEARNING_RATE = 1e-4
    USE_DISTILLATION = True
    USE_EDGE_LOSS = False
    TEACHER_CHECKPOINT = 'results/checkpoints/teacher_baseline_best.pth'


class EdgeAwareConfig(Config):
    """Configuration for edge-aware distillation"""
    EXPERIMENT_NAME = 'student_distilled_edge'
    NUM_EPOCHS = 150
    BATCH_SIZE = 12
    LEARNING_RATE = 1e-4
    USE_DISTILLATION = True
    USE_EDGE_LOSS = True
    TEACHER_CHECKPOINT = 'results/checkpoints/teacher_baseline_best.pth'


# Ablation study configs
class AblationAlpha05Config(DistillationConfig):
    EXPERIMENT_NAME = 'ablation_alpha_0.5'
    ALPHA = 0.5
    BETA = 0.5


class AblationAlpha07Config(DistillationConfig):
    EXPERIMENT_NAME = 'ablation_alpha_0.7'
    ALPHA = 0.7
    BETA = 0.3


class AblationAlpha03Config(DistillationConfig):
    EXPERIMENT_NAME = 'ablation_alpha_0.3'
    ALPHA = 0.3
    BETA = 0.7