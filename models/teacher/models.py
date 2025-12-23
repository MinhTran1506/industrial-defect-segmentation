"""
Teacher models for knowledge distillation
Implements DeepLabV3+ and SegFormer-B2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ with ResNet-50 backbone
    High-capacity teacher model
    Supports optional edge detection for edge-aware training
    """
    
    def __init__(self, num_classes=2, backbone='resnet50', pretrained=True, use_edge_head=False):
        super(DeepLabV3Plus, self).__init__()
        
        self.model = smp.DeepLabV3Plus(
            encoder_name=backbone,
            encoder_weights='imagenet' if pretrained else None,
            in_channels=3,
            classes=num_classes,
            activation=None  # We'll apply sigmoid/softmax later
        )
        
        self.num_classes = num_classes
        self.use_edge_head = use_edge_head
        
        # Optional edge detection head
        if self.use_edge_head:
            self.edge_head = nn.Sequential(
                nn.Conv2d(num_classes, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 1, kernel_size=3, padding=1)
            )
    
    def forward(self, x):
        """
        Args:
            x: Input image tensor (B, 3, H, W)
        
        Returns:
            output: Segmentation logits (B, num_classes, H, W)
            edge_output: Edge predictions (B, 1, H, W) if use_edge_head=True, otherwise None
        """
        output = self.model(x)
        
        if self.use_edge_head:
            edge_output = self.edge_head(output)
            return output, edge_output
        else:
            return output
    
    def get_feature_maps(self, x):
        """
        Extract intermediate feature maps for distillation
        Returns features at multiple scales
        """
        features = {}
        
        # Encoder features
        encoder = self.model.encoder
        x_enc = x
        
        for i, layer in enumerate(encoder.children()):
            x_enc = layer(x_enc)
            if i in [2, 4, 6, 8]:  # Skip connections
                features[f'encoder_{i}'] = x_enc
        
        return features


class SegFormerB2(nn.Module):
    """
    SegFormer-B2 model
    Transformer-based teacher model (alternative to DeepLabV3+)
    """
    
    def __init__(self, num_classes=2, pretrained=True):
        super(SegFormerB2, self).__init__()
        
        # Note: requires mmseg installation
        # For simplicity, we'll use smp's implementation if available
        try:
            from transformers import SegformerForSemanticSegmentation
            
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                "nvidia/segformer-b2-finetuned-ade-512-512",
                num_labels=num_classes,
                ignore_mismatched_sizes=True
            )
        except:
            # Fallback to U-Net with EfficientNet backbone (similar capacity)
            print("Warning: SegFormer not available, using EfficientNet-B4 U-Net as teacher")
            self.model = smp.Unet(
                encoder_name='efficientnet-b4',
                encoder_weights='imagenet' if pretrained else None,
                in_channels=3,
                classes=num_classes,
                activation=None
            )
        
        self.num_classes = num_classes
    
    def forward(self, x):
        """Forward pass"""
        try:
            outputs = self.model(x)
            if hasattr(outputs, 'logits'):
                return outputs.logits
            return outputs
        except:
            return self.model(x)


def get_teacher_model(model_name='DeepLabV3Plus', num_classes=2, backbone='resnet50', use_edge_head=False):
    """
    Factory function to create teacher models
    
    Args:
        model_name: 'DeepLabV3Plus' or 'SegFormerB2'
        num_classes: Number of segmentation classes
        backbone: Backbone architecture for DeepLabV3+
        use_edge_head: Whether to include edge detection head
    
    Returns:
        Teacher model
    """
    if model_name == 'DeepLabV3Plus':
        return DeepLabV3Plus(num_classes=num_classes, backbone=backbone, use_edge_head=use_edge_head)
    elif model_name == 'SegFormerB2':
        return SegFormerB2(num_classes=num_classes)
    else:
        raise ValueError(f"Unknown teacher model: {model_name}")


def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def calculate_flops(model, input_size=(1, 3, 512, 512)):
    """
    Calculate FLOPs (approximate)
    Requires ptflops or thop library
    """
    try:
        from ptflops import get_model_complexity_info
        
        macs, params = get_model_complexity_info(
            model, 
            input_size[1:], 
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False
        )
        flops = 2 * macs  # 1 MAC = 2 FLOPs
        return flops, params
    except:
        print("Warning: ptflops not installed. Install with: pip install ptflops")
        return None, count_parameters(model)


if __name__ == "__main__":
    # Test teacher models
    print("Testing Teacher Models")
    print("=" * 70)
    
    # Test DeepLabV3+
    print("\n1. DeepLabV3+ (ResNet-50)")
    model = DeepLabV3Plus(num_classes=2, backbone='resnet50')
    x = torch.randn(2, 3, 512, 512)
    
    output = model(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"   Parameters: {count_parameters(model):,}")
    
    # Test feature extraction
    features = model.get_feature_maps(x)
    print(f"   Feature maps: {list(features.keys())}")
    
    # Test SegFormer
    print("\n2. SegFormer-B2 (or fallback)")
    model2 = SegFormerB2(num_classes=2)
    output2 = model2(x)
    print(f"   Input shape: {x.shape}")
    print(f"   Output shape: {output2.shape}")
    print(f"   Parameters: {count_parameters(model2):,}")
    
    print("\n" + "=" * 70)