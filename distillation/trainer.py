"""
Training script with knowledge distillation support
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from tqdm import tqdm
import os
import numpy as np
from collections import defaultdict
import time


class Trainer:
    """
    Trainer class for segmentation with optional knowledge distillation
    """
    
    def __init__(self, config, model, train_loader, val_loader, 
                 criterion, teacher_model=None):
        """
        Args:
            config: Configuration object
            model: Student model
            train_loader: Training dataloader
            val_loader: Validation dataloader
            criterion: Loss function
            teacher_model: Teacher model (optional, for distillation)
        """
        self.config = config
        self.model = model.to(config.DEVICE)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.teacher_model = teacher_model
        
        if self.teacher_model is not None:
            self.teacher_model = self.teacher_model.to(config.DEVICE)
            self.teacher_model.eval()
            for param in self.teacher_model.parameters():
                param.requires_grad = False
        
        # Setup optimizer
        self.optimizer = self._get_optimizer()
        
        # Setup scheduler
        self.scheduler = self._get_scheduler()
        
        # Tracking
        self.best_metric = 0.0
        self.current_epoch = 0
        self.history = defaultdict(list)
        self.patience_counter = 0
        
        # Create checkpoint directory
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    
    def _get_optimizer(self):
        """Create optimizer"""
        if self.config.OPTIMIZER == 'Adam':
            return optim.Adam(
                self.model.parameters(),
                lr=self.config.LEARNING_RATE,
                weight_decay=self.config.WEIGHT_DECAY
            )
        elif self.config.OPTIMIZER == 'AdamW':
            return optim.AdamW(
                self.model.parameters(),
                lr=self.config.LEARNING_RATE,
                weight_decay=self.config.WEIGHT_DECAY
            )
        elif self.config.OPTIMIZER == 'SGD':
            return optim.SGD(
                self.model.parameters(),
                lr=self.config.LEARNING_RATE,
                momentum=self.config.MOMENTUM,
                weight_decay=self.config.WEIGHT_DECAY
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.OPTIMIZER}")
    
    def _get_scheduler(self):
        """Create learning rate scheduler"""
        if self.config.LR_SCHEDULER == 'CosineAnnealing':
            return CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.NUM_EPOCHS
            )
        elif self.config.LR_SCHEDULER == 'StepLR':
            return StepLR(
                self.optimizer,
                step_size=self.config.LR_STEP_SIZE,
                gamma=self.config.LR_GAMMA
            )
        elif self.config.LR_SCHEDULER == 'ReduceLROnPlateau':
            return ReduceLROnPlateau(
                self.optimizer,
                mode='max',
                factor=0.5,
                patience=10,
                verbose=True
            )
        else:
            return None
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        
        epoch_losses = defaultdict(float)
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            images = batch['image'].to(self.config.DEVICE)
            masks = batch['mask'].to(self.config.DEVICE)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Get teacher outputs if distilling
            teacher_output = None
            if self.config.USE_DISTILLATION and self.teacher_model is not None:
                with torch.no_grad():
                    teacher_output = self.teacher_model(images)
            
            # Student forward pass
            edge_pred = None
            if self.config.USE_EDGE_LOSS:
                # Model returns both segmentation and edge predictions
                student_output, edge_pred = self.model(images)
            else:
                student_output = self.model(images)
            
            # Compute loss
            loss, loss_dict = self.criterion(
                student_output,
                masks,
                teacher_output=teacher_output,
                edge_pred=edge_pred
            )
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Track losses
            for key, value in loss_dict.items():
                epoch_losses[key] += value
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'lr': f"{self.optimizer.param_groups[0]['lr']:.6f}"
            })
        
        # Average losses
        num_batches = len(self.train_loader)
        epoch_losses = {k: v / num_batches for k, v in epoch_losses.items()}
        
        return epoch_losses
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        
        val_losses = defaultdict(float)
        all_metrics = defaultdict(list)
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                images = batch['image'].to(self.config.DEVICE)
                masks = batch['mask'].to(self.config.DEVICE)
                
                # Forward pass
                teacher_output = None
                if self.config.USE_DISTILLATION and self.teacher_model is not None:
                    teacher_output = self.teacher_model(images)
                
                edge_pred = None
                if self.config.USE_EDGE_LOSS:
                    student_output, edge_pred = self.model(images)
                else:
                    student_output = self.model(images)
                
                # Compute loss
                loss, loss_dict = self.criterion(
                    student_output,
                    masks,
                    teacher_output=teacher_output,
                    edge_pred=edge_pred
                )
                
                for key, value in loss_dict.items():
                    val_losses[key] += value
                
                # Compute metrics
                metrics = self.compute_metrics(student_output, masks)
                for key, value in metrics.items():
                    all_metrics[key].append(value)
        
        # Average losses and metrics
        num_batches = len(self.val_loader)
        val_losses = {k: v / num_batches for k, v in val_losses.items()}
        val_metrics = {k: np.mean(v) for k, v in all_metrics.items()}
        
        return val_losses, val_metrics
    
    def compute_metrics(self, pred, target):
        """
        Compute segmentation metrics
        
        Args:
            pred: Predictions (B, C, H, W) or (B, 1, H, W)
            target: Ground truth (B, 1, H, W)
        
        Returns:
            Dictionary of metrics
        """
        # Handle multi-channel predictions by taking only the positive class
        if pred.dim() == 4 and pred.shape[1] > 1:
            pred = pred[:, 1:2, :, :]  # Take only the positive class logits
        
        pred_binary = (torch.sigmoid(pred) > 0.5).float()
        target_binary = (target > 0.5).float()
        
        # Flatten
        pred_flat = pred_binary.view(-1)
        target_flat = target_binary.view(-1)
        
        # True positives, false positives, false negatives
        tp = (pred_flat * target_flat).sum().item()
        fp = (pred_flat * (1 - target_flat)).sum().item()
        fn = ((1 - pred_flat) * target_flat).sum().item()
        tn = ((1 - pred_flat) * (1 - target_flat)).sum().item()
        
        # Calculate metrics
        epsilon = 1e-7
        
        precision = tp / (tp + fp + epsilon)
        recall = tp / (tp + fn + epsilon)
        f1 = 2 * precision * recall / (precision + recall + epsilon)
        
        # IoU (Intersection over Union)
        intersection = tp
        union = tp + fp + fn
        iou = intersection / (union + epsilon)
        
        # Dice coefficient
        dice = 2 * tp / (2 * tp + fp + fn + epsilon)
        
        return {
            'mIoU': iou,
            'Dice': dice,
            'Precision': precision,
            'Recall': recall,
            'F1': f1
        }
    
    def save_checkpoint(self, epoch, metric, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metric': metric,
            'config': self.config.__dict__
        }
        
        # Save regular checkpoint
        if not self.config.SAVE_BEST_ONLY or epoch % self.config.SAVE_FREQUENCY == 0:
            path = os.path.join(
                self.config.CHECKPOINT_DIR,
                f"{self.config.EXPERIMENT_NAME}_epoch_{epoch}.pth"
            )
            torch.save(checkpoint, path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(
                self.config.CHECKPOINT_DIR,
                f"{self.config.EXPERIMENT_NAME}_best.pth"
            )
            torch.save(checkpoint, best_path)
            print(f"✓ Saved best model with mIoU: {metric:.4f}")
    
    def train(self):
        """Main training loop"""
        print(f"\n{'='*70}")
        print(f"Training: {self.config.EXPERIMENT_NAME}")
        print(f"{'='*70}\n")
        
        for epoch in range(1, self.config.NUM_EPOCHS + 1):
            self.current_epoch = epoch
            start_time = time.time()
            
            # Train
            train_losses = self.train_epoch()
            
            # Validate
            val_losses, val_metrics = self.validate()
            
            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['mIoU'])
                else:
                    self.scheduler.step()
            
            # Track history
            self.history['train_loss'].append(train_losses['total_loss'])
            self.history['val_loss'].append(val_losses['total_loss'])
            for key, value in val_metrics.items():
                self.history[key].append(value)
            
            # Print epoch summary
            epoch_time = time.time() - start_time
            print(f"\nEpoch {epoch}/{self.config.NUM_EPOCHS} - {epoch_time:.2f}s")
            print(f"Train Loss: {train_losses['total_loss']:.4f}")
            print(f"Val Loss: {val_losses['total_loss']:.4f}")
            print(f"Metrics: mIoU={val_metrics['mIoU']:.4f}, "
                  f"Dice={val_metrics['Dice']:.4f}, "
                  f"F1={val_metrics['F1']:.4f}")
            
            # Save checkpoint
            is_best = val_metrics['mIoU'] > self.best_metric
            if is_best:
                self.best_metric = val_metrics['mIoU']
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            self.save_checkpoint(epoch, val_metrics['mIoU'], is_best=is_best)
            
            # Early stopping
            if self.config.USE_EARLY_STOPPING:
                if self.patience_counter >= self.config.PATIENCE:
                    print(f"\n⚠️ Early stopping triggered after {epoch} epochs")
                    break
        
        print(f"\n{'='*70}")
        print(f"Training completed! Best mIoU: {self.best_metric:.4f}")
        print(f"{'='*70}\n")
        
        return self.history


if __name__ == "__main__":
    print("Trainer module loaded successfully")