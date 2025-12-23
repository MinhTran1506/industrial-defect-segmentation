"""
Script to train the teacher model (baseline)
This establishes the upper-bound performance
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import random
import numpy as np
from configs.config import TeacherConfig
from datasets.dataset import get_dataloader
from models.teacher.models import get_teacher_model
from distillation.losses import CombinedLoss
from distillation.trainer import Trainer
import argparse


def set_seed(seed):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(args):
    # Configuration
    config = TeacherConfig()
    
    # Override with command line arguments
    if args.dataset:
        config.DATASET_NAME = args.dataset
    if args.model:
        config.TEACHER_MODEL = args.model
    if args.epochs:
        config.NUM_EPOCHS = args.epochs
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size
    
    # Set seed
    set_seed(config.SEED)
    
    # Display configuration
    config.display()
    
    # Create dataloaders
    print("\nLoading datasets...")
    train_loader = get_dataloader(config, split='train')
    val_loader = get_dataloader(config, split='test')
    print(f"✓ Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    # Create model
    print(f"\nBuilding teacher model: {config.TEACHER_MODEL}")
    model = get_teacher_model(
        model_name=config.TEACHER_MODEL,
        num_classes=config.NUM_CLASSES,
        backbone=config.TEACHER_BACKBONE,
        use_edge_head=config.USE_EDGE_LOSS
    )
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"✓ Model created with {num_params:,} parameters")
    
    # Create loss function
    criterion = CombinedLoss(config)
    
    # Create trainer
    trainer = Trainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        teacher_model=None  # No distillation for teacher
    )
    
    # Train
    print("\nStarting training...\n")
    history = trainer.train()
    
    # Save training history
    import pickle
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    history_path = os.path.join(config.RESULTS_DIR, f"{config.EXPERIMENT_NAME}_history.pkl")
    with open(history_path, 'wb') as f:
        pickle.dump(history, f)
    print(f"\n💾 Training history saved to {history_path}")
    
    print("\n✓ Teacher training completed successfully!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Teacher Model')
    parser.add_argument('--dataset', type=str, default='KolektorSDD',
                        help='Dataset name (KolektorSDD or NEU_Seg)')
    parser.add_argument('--model', type=str, default='DeepLabV3Plus',
                        help='Teacher model architecture')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Batch size')
    
    args = parser.parse_args()
    main(args)