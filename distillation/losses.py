"""
Loss functions for segmentation and knowledge distillation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np


class DiceLoss(nn.Module):
    """Dice loss for segmentation"""
    
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predicted segmentation (B, C, H, W) or (B, 1, H, W)
            target: Ground truth (B, 1, H, W) or (B, H, W)
        """
        # Handle multi-channel predictions by taking only the positive class (channel 1)
        if pred.dim() == 4 and pred.shape[1] > 1:
            pred = pred[:, 1:2, :, :]  # Take only the positive class logits
        
        # Apply sigmoid to predictions
        pred = torch.sigmoid(pred)
        
        # Ensure target is the right shape
        if target.dim() == 3:
            target = target.unsqueeze(1)
        
        # Flatten predictions and targets
        pred = pred.view(-1)
        target = target.view(-1)
        
        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)
        
        return 1 - dice


class DiceBCELoss(nn.Module):
    """Combined Dice and Binary Cross Entropy loss"""
    
    def __init__(self, dice_weight=0.5, bce_weight=0.5):
        super(DiceBCELoss, self).__init__()
        self.dice = DiceLoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
    
    def forward(self, pred, target):
        """
        Calculate combined loss
        
        Args:
            pred: (B, C, H, W) or (B, 1, H, W)
            target: (B, 1, H, W) or (B, H, W)
        """
        # Handle multi-channel predictions by taking only the positive class
        if pred.dim() == 4 and pred.shape[1] > 1:
            pred = pred[:, 1:2, :, :]  # Take only the positive class logits
        
        # Ensure target is 4D
        if target.dim() == 3:
            target = target.unsqueeze(1)
        
        dice_loss = self.dice(pred, target)
        bce_loss = self.bce(pred, target)
        
        return self.dice_weight * dice_loss + self.bce_weight * bce_loss


class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance"""
    
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predictions (B, C, H, W) or (B, 1, H, W)
            target: Targets (B, 1, H, W) or (B, H, W)
        """
        # Handle multi-channel predictions by taking only the positive class
        if pred.dim() == 4 and pred.shape[1] > 1:
            pred = pred[:, 1:2, :, :]  # Take only the positive class logits
        
        # Ensure target is 4D
        if target.dim() == 3:
            target = target.unsqueeze(1)
        
        pred_sigmoid = torch.sigmoid(pred)
        
        # Focal loss formula
        ce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        p_t = pred_sigmoid * target + (1 - pred_sigmoid) * (1 - target)
        focal_weight = (1 - p_t) ** self.gamma
        
        if self.alpha >= 0:
            alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
            focal_weight = alpha_t * focal_weight
        
        focal_loss = focal_weight * ce_loss
        
        return focal_loss.mean()


class DistillationLoss(nn.Module):
    """
    Knowledge Distillation Loss
    Uses KL divergence between teacher and student outputs
    """
    
    def __init__(self, temperature=4.0):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.kl_div = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, student_logits, teacher_logits):
        """
        Args:
            student_logits: Student model output (B, C, H, W)
            teacher_logits: Teacher model output (B, C, H, W)
        
        Returns:
            Distillation loss
        """
        # Apply temperature scaling
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        
        # KL divergence loss
        loss = self.kl_div(student_soft, teacher_soft) * (self.temperature ** 2)
        
        return loss


class EdgeLoss(nn.Module):
    """
    Edge-aware loss for enhancing boundary detection
    """
    
    def __init__(self, edge_weight=1.0):
        super(EdgeLoss, self).__init__()
        self.edge_weight = edge_weight
        self.bce = nn.BCEWithLogitsLoss()
    
    def extract_edges_canny(self, mask):
        """
        Extract edges from mask using Canny edge detection
        
        Args:
            mask: Binary mask tensor (B, 1, H, W)
        
        Returns:
            Edge map tensor (B, 1, H, W)
        """
        device = mask.device
        batch_size = mask.shape[0]
        edges = []
        
        for i in range(batch_size):
            # Convert to numpy
            mask_np = (mask[i, 0].cpu().numpy() * 255).astype(np.uint8)
            
            # Apply Canny edge detection
            edge_np = cv2.Canny(mask_np, threshold1=50, threshold2=150)
            edge_np = (edge_np > 0).astype(np.float32)
            
            # Convert back to tensor
            edge_tensor = torch.from_numpy(edge_np).unsqueeze(0)
            edges.append(edge_tensor)
        
        edges = torch.stack(edges, dim=0).to(device)
        return edges
    
    def extract_edges_sobel(self, mask):
        """
        Extract edges using Sobel operator
        
        Args:
            mask: Binary mask tensor (B, 1, H, W)
        
        Returns:
            Edge map tensor (B, 1, H, W)
        """
        # Sobel kernels
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                                dtype=torch.float32, device=mask.device).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                                dtype=torch.float32, device=mask.device).view(1, 1, 3, 3)
        
        # Apply Sobel filters
        edge_x = F.conv2d(mask, sobel_x, padding=1)
        edge_y = F.conv2d(mask, sobel_y, padding=1)
        
        # Compute gradient magnitude
        edges = torch.sqrt(edge_x ** 2 + edge_y ** 2)
        edges = (edges > 0.1).float()
        
        return edges
    
    def forward(self, edge_pred, mask, method='sobel'):
        """
        Compute edge loss
        
        Args:
            edge_pred: Predicted edge map (B, 1, H, W)
            mask: Ground truth mask (B, 1, H, W)
            method: 'canny' or 'sobel'
        
        Returns:
            Edge loss
        """
        # Extract edges from ground truth mask
        if method == 'canny':
            edge_gt = self.extract_edges_canny(mask)
        else:
            edge_gt = self.extract_edges_sobel(mask)
        
        # Compute BCE loss
        loss = self.bce(edge_pred, edge_gt)
        
        return loss * self.edge_weight


class CombinedLoss(nn.Module):
    """
    Combined loss for distillation with edge awareness
    L = α * L_seg + β * L_distill + γ * L_edge
    """
    
    def __init__(self, config):
        super(CombinedLoss, self).__init__()
        
        self.config = config
        
        # Segmentation loss
        if config.SEG_LOSS == 'DiceBCE':
            self.seg_loss = DiceBCELoss()
        elif config.SEG_LOSS == 'FocalLoss':
            self.seg_loss = FocalLoss()
        else:
            self.seg_loss = nn.BCEWithLogitsLoss()
        
        # Distillation loss
        if config.USE_DISTILLATION:
            self.distill_loss = DistillationLoss(temperature=config.TEMPERATURE)
        
        # Edge loss
        if config.USE_EDGE_LOSS:
            self.edge_loss = EdgeLoss()
        
        self.alpha = config.ALPHA
        self.beta = config.BETA
        self.gamma = config.GAMMA
    
    def forward(self, student_output, target, teacher_output=None, edge_pred=None):
        """
        Compute combined loss
        
        Args:
            student_output: Student predictions (B, C, H, W)
            target: Ground truth mask (B, 1, H, W)
            teacher_output: Teacher predictions (optional)
            edge_pred: Edge predictions (optional)
        
        Returns:
            total_loss, loss_dict
        """
        losses = {}
        
        # Segmentation loss
        seg_loss = self.seg_loss(student_output, target)
        losses['seg_loss'] = seg_loss.item()
        total_loss = self.alpha * seg_loss
        
        # Distillation loss
        if self.config.USE_DISTILLATION and teacher_output is not None:
            distill_loss = self.distill_loss(student_output, teacher_output)
            losses['distill_loss'] = distill_loss.item()
            total_loss += self.beta * distill_loss
        
        # Edge loss
        if self.config.USE_EDGE_LOSS and edge_pred is not None:
            edge_loss_val = self.edge_loss(
                edge_pred, 
                target, 
                method=self.config.EDGE_DETECTION_METHOD
            )
            losses['edge_loss'] = edge_loss_val.item()
            total_loss += self.gamma * edge_loss_val
        
        losses['total_loss'] = total_loss.item()
        
        return total_loss, losses


if __name__ == "__main__":
    # Test loss functions
    print("Testing Loss Functions")
    print("=" * 70)
    
    # Create dummy data
    batch_size, channels, height, width = 4, 1, 256, 256
    pred = torch.randn(batch_size, channels, height, width)
    target = torch.randint(0, 2, (batch_size, 1, height, width)).float()
    
    # Test individual losses
    print("\n1. Dice Loss")
    dice = DiceLoss()
    loss = dice(pred, target)
    print(f"   Loss: {loss.item():.4f}")
    
    print("\n2. Dice-BCE Loss")
    dice_bce = DiceBCELoss()
    loss = dice_bce(pred, target)
    print(f"   Loss: {loss.item():.4f}")
    
    print("\n3. Focal Loss")
    focal = FocalLoss()
    loss = focal(pred, target)
    print(f"   Loss: {loss.item():.4f}")
    
    print("\n4. Distillation Loss")
    teacher_pred = torch.randn(batch_size, channels, height, width)
    distill = DistillationLoss(temperature=4.0)
    loss = distill(pred, teacher_pred)
    print(f"   Loss: {loss.item():.4f}")
    
    print("\n5. Edge Loss")
    edge_pred = torch.randn(batch_size, 1, height, width)
    edge_loss = EdgeLoss()
    loss = edge_loss(edge_pred, target, method='sobel')
    print(f"   Loss: {loss.item():.4f}")
    
    print("\n" + "=" * 70)