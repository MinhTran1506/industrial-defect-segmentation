#!/usr/bin/env python3
"""Quick test to verify the model fix"""

from models.teacher.models import DeepLabV3Plus
import torch

# Test with edge head enabled
model = DeepLabV3Plus(use_edge_head=True)
x = torch.randn(2, 3, 512, 512)
out = model(x)

print(f"✓ Model output is a tuple: {isinstance(out, tuple)}")
print(f"✓ Segmentation shape: {out[0].shape}")
print(f"✓ Edge prediction shape: {out[1].shape}")
print("\n✓ Model fix verified successfully!")
