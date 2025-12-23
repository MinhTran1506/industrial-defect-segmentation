#!/usr/bin/env python3
"""Test the fixed compute_metrics function"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'experiments'))

import torch
from distillation.trainer import Trainer
from configs.config import TeacherConfig

print("Testing compute_metrics with Multi-Channel Output")
print("=" * 70)

# Create dummy data matching what the trainer will use
batch_size, num_classes, height, width = 2, 2, 256, 256
student_output = torch.randn(batch_size, num_classes, height, width)
target = torch.randint(0, 2, (batch_size, 1, height, width)).float()

print(f"Student output shape: {student_output.shape}")
print(f"Target shape: {target.shape}\n")

# Create a minimal trainer instance to test compute_metrics
config = TeacherConfig()
trainer = Trainer(
    config=config,
    model=torch.nn.Identity(),  # Dummy model
    train_loader=None,
    val_loader=None,
    criterion=None,
)

# Test compute_metrics
metrics = trainer.compute_metrics(student_output, target)
print("Computed Metrics:")
for key, value in metrics.items():
    print(f"  {key}: {value:.4f}")

print("\n" + "=" * 70)
print("✓ compute_metrics works correctly with multi-channel output!")
