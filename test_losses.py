#!/usr/bin/env python3
"""Test the fixed loss functions"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'experiments'))

import torch
from distillation.losses import DiceLoss, DiceBCELoss, FocalLoss, CombinedLoss
from configs.config import TeacherConfig

print("Testing Loss Functions with Multi-Channel Output")
print("=" * 70)

# Create dummy data matching what the trainer will use
batch_size, num_classes, height, width = 2, 2, 256, 256
student_output = torch.randn(batch_size, num_classes, height, width)
target = torch.randint(0, 2, (batch_size, 1, height, width)).float()
edge_pred = torch.randn(batch_size, 1, height, width)

print(f"Student output shape: {student_output.shape}")
print(f"Target shape: {target.shape}")
print(f"Edge pred shape: {edge_pred.shape}\n")

# Test DiceLoss
print("1. Testing DiceLoss")
dice = DiceLoss()
loss = dice(student_output, target)
print(f"   ✓ DiceLoss output: {loss.item():.4f}\n")

# Test DiceBCELoss
print("2. Testing DiceBCELoss")
dice_bce = DiceBCELoss()
loss = dice_bce(student_output, target)
print(f"   ✓ DiceBCELoss output: {loss.item():.4f}\n")

# Test FocalLoss
print("3. Testing FocalLoss")
focal = FocalLoss()
loss = focal(student_output, target)
print(f"   ✓ FocalLoss output: {loss.item():.4f}\n")

# Test CombinedLoss
print("4. Testing CombinedLoss (with edge loss)")
config = TeacherConfig()
combined = CombinedLoss(config)
loss, loss_dict = combined(student_output, target, edge_pred=edge_pred)
print(f"   ✓ Total Loss: {loss.item():.4f}")
print(f"   ✓ Loss components: {loss_dict}\n")

print("=" * 70)
print("✓ All loss functions work correctly with multi-channel output!")
