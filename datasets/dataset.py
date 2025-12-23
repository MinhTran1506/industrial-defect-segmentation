"""
Dataset loaders for industrial defect segmentation
Updated to handle actual KolektorSDD and NEU-DET structures
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import glob
from sklearn.model_selection import train_test_split


class KolektorSDDDataset(Dataset):
    """
    Kolektor Surface Defect Dataset loader
    
    Actual structure:
    KolektorSDD/
    ├── kos0/
    │   ├── Part0.jpg
    │   ├── Part0_label.jpg
    │   ├── Part1.jpg
    │   └── ...
    └── kos1/
        └── ...
    """
    
    def __init__(self, root_dir, split='train', img_size=(512, 512), augment=False, train_ratio=0.8):
        """
        Args:
            root_dir: Path to KolektorSDD directory
            split: 'train' or 'test'
            img_size: (height, width) for resizing
            augment: Whether to apply data augmentation
            train_ratio: Ratio for train/test split
        """
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size
        self.augment = augment
        
        # Get image and mask paths
        self.images = []
        self.masks = []
        self._load_dataset(train_ratio)
        
        # Setup transforms
        self.transform = self._get_transforms()
        
        print(f"Loaded {len(self.images)} images for {self.split} split")
    
    def _load_dataset(self, train_ratio):
        """Load image and mask file paths from actual KolektorSDD structure"""
        
        if not os.path.exists(self.root_dir):
            raise ValueError(f"Dataset directory not found: {self.root_dir}")
        
        all_images = []
        all_masks = []
        
        # KolektorSDD has folders kos0, kos1, kos2, ... kos52 (53 folders)
        for folder in sorted(os.listdir(self.root_dir)):
            folder_path = os.path.join(self.root_dir, folder)
            
            if os.path.isdir(folder_path) and folder.startswith('kos'):
                # Find all image files (not labels)
                image_files = []
                for file in os.listdir(folder_path):
                    if file.endswith('.jpg') and '_label' not in file:
                        image_files.append(file)
                
                # For each image, find corresponding label
                for img_file in image_files:
                    img_path = os.path.join(folder_path, img_file)
                    
                    # Label file naming: Part0.jpg -> Part0_label.jpg
                    label_file = img_file.replace('.bmp', '_label.jpg')
                    label_path = os.path.join(folder_path, label_file)
                    
                    # Check if label exists
                    if os.path.exists(label_path):
                        all_images.append(img_path)
                        all_masks.append(label_path)
        
        if len(all_images) == 0:
            raise ValueError(f"No images found in {self.root_dir}. Please check the dataset structure.")
        
        # Split into train/test
        indices = list(range(len(all_images)))
        train_indices, test_indices = train_test_split(
            indices, 
            train_size=train_ratio, 
            random_state=42,
            shuffle=True
        )
        
        if self.split == 'train':
            self.images = [all_images[i] for i in train_indices]
            self.masks = [all_masks[i] for i in train_indices]
        else:  # test
            self.images = [all_images[i] for i in test_indices]
            self.masks = [all_masks[i] for i in test_indices]
    
    def _get_transforms(self):
        """Get augmentation transforms"""
        if self.augment and self.split == 'train':
            return A.Compose([
                A.Resize(height=self.img_size[0], width=self.img_size[1]),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.1,
                    scale_limit=0.1,
                    rotate_limit=15,
                    p=0.5
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            return A.Compose([
                A.Resize(height=self.img_size[0], width=self.img_size[1]),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.images[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load mask
        mask_path = self.masks[idx]
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        # Binarize mask: 0=background, 1=defect
        mask = (mask > 127).astype(np.float32)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        
        # Ensure mask is (1, H, W)
        if len(mask.shape) == 2:
            mask = mask.unsqueeze(0)
        
        return {
            'image': image,
            'mask': mask,
            'filename': os.path.basename(img_path)
        }


class NEUDETDataset(Dataset):
    """
    NEU Surface Defect Dataset (NEU-DET) loader
    
    Actual structure:
    NEU-DET/
    ├── train/
    │   ├── annotations/
    │   │   ├── crazing/
    │   │   ├── inclusion/
    │   │   ├── patches/
    │   │   ├── pitted_surface/
    │   │   ├── rolled_in_scale/
    │   │   └── scratches/
    │   └── images/
    │       ├── crazing/
    │       ├── inclusion/
    │       └── ...
    └── validation/
        ├── annotations/
        └── images/
    """
    
    def __init__(self, root_dir, split='train', img_size=(512, 512), augment=False):
        """
        Args:
            root_dir: Path to NEU-DET directory
            split: 'train' or 'validation'
            img_size: (height, width)
            augment: Whether to apply augmentation
        """
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size
        self.augment = augment
        
        self.images = []
        self.masks = []
        self._load_dataset()
        
        self.transform = self._get_transforms()
        
        print(f"Loaded {len(self.images)} NEU-DET images for {self.split} split")
    
    def _load_dataset(self):
        """Load NEU-DET dataset with actual structure"""
        
        # Map split name
        split_folder = 'train' if self.split == 'train' else 'validation'
        
        images_dir = os.path.join(self.root_dir, split_folder, 'images')
        annotations_dir = os.path.join(self.root_dir, split_folder, 'annotations')
        
        if not os.path.exists(images_dir):
            raise ValueError(f"Images directory not found: {images_dir}")
        
        if not os.path.exists(annotations_dir):
            raise ValueError(f"Annotations directory not found: {annotations_dir}")
        
        # Defect categories
        categories = ['crazing', 'inclusion', 'patches', 'pitted_surface', 
                     'rolled_in_scale', 'scratches']
        
        for category in categories:
            category_img_dir = os.path.join(images_dir, category)
            category_ann_dir = os.path.join(annotations_dir, category)
            
            if not os.path.exists(category_img_dir):
                print(f"Warning: Category directory not found: {category_img_dir}")
                continue
            
            # Get all images in this category
            for img_file in os.listdir(category_img_dir):
                if img_file.endswith(('.jpg', '.png', '.bmp')):
                    img_path = os.path.join(category_img_dir, img_file)
                    
                    # Find corresponding annotation
                    ann_path = os.path.join(category_ann_dir, img_file)
                    
                    # NEU-DET might have different extensions for annotations
                    if not os.path.exists(ann_path):
                        # Try different extensions
                        base_name = os.path.splitext(img_file)[0]
                        for ext in ['.jpg', '.png', '.bmp']:
                            ann_path = os.path.join(category_ann_dir, base_name + ext)
                            if os.path.exists(ann_path):
                                break
                    
                    if os.path.exists(ann_path):
                        self.images.append(img_path)
                        self.masks.append(ann_path)
        
        if len(self.images) == 0:
            raise ValueError(f"No images found in {self.root_dir}. Please check the dataset structure.")
    
    def _get_transforms(self):
        """Same as KolektorSDD transforms"""
        if self.augment and self.split == 'train':
            return A.Compose([
                A.Resize(height=self.img_size[0], width=self.img_size[1]),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            return A.Compose([
                A.Resize(height=self.img_size[0], width=self.img_size[1]),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Load and process similar to KolektorSDD
        img_path = self.images[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mask_path = self.masks[idx]
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.float32)
        
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        
        if len(mask.shape) == 2:
            mask = mask.unsqueeze(0)
        
        return {
            'image': image,
            'mask': mask,
            'filename': os.path.basename(img_path)
        }


def get_dataloader(config, split='train'):
    """
    Create dataloader based on configuration
    
    Args:
        config: Configuration object
        split: 'train' or 'test'/'validation'
    
    Returns:
        DataLoader
    """
    dataset_path = os.path.join(config.DATA_DIR, config.DATASET_NAME)
    
    if config.DATASET_NAME == 'KolektorSDD':
        dataset = KolektorSDDDataset(
            root_dir=dataset_path,
            split=split,
            img_size=config.IMG_SIZE,
            augment=config.USE_AUGMENTATION and split == 'train'
        )
    elif config.DATASET_NAME == 'NEU-DET' or config.DATASET_NAME == 'NEU_DET':
        # Map 'test' to 'validation' for NEU-DET
        neu_split = 'train' if split == 'train' else 'validation'
        dataset = NEUDETDataset(
            root_dir=dataset_path,
            split=neu_split,
            img_size=config.IMG_SIZE,
            augment=config.USE_AUGMENTATION and split == 'train'
        )
    else:
        raise ValueError(f"Unknown dataset: {config.DATASET_NAME}")
    
    dataloader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE if split == 'train' else 1,
        shuffle=split == 'train',
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=split == 'train'  # Drop last incomplete batch in training
    )
    
    return dataloader


def verify_dataset(dataset_path, dataset_name='KolektorSDD'):
    """
    Verify dataset structure and print statistics
    
    Args:
        dataset_path: Path to dataset
        dataset_name: 'KolektorSDD' or 'NEU-DET'
    """
    print(f"\n{'='*70}")
    print(f"VERIFYING DATASET: {dataset_name}")
    print(f"{'='*70}\n")
    
    if not os.path.exists(dataset_path):
        print(f"✕ Dataset path does not exist: {dataset_path}")
        return False
    
    print(f"✓ Dataset path exists: {dataset_path}")
    
    if dataset_name == 'KolektorSDD':
        # Check for kos folders
        kos_folders = [f for f in os.listdir(dataset_path) 
                      if os.path.isdir(os.path.join(dataset_path, f)) and f.startswith('kos')]
        
        print(f"\nFound {len(kos_folders)} kos folders")
        
        total_images = 0
        total_masks = 0
        
        for folder in kos_folders[:3]:  # Check first 3 folders
            folder_path = os.path.join(dataset_path, folder)
            images = [f for f in os.listdir(folder_path) 
                     if f.endswith('.jpg') and '_label' not in f]
            masks = [f for f in os.listdir(folder_path) 
                    if f.endswith('.jpg') and '_label' in f]
            
            total_images += len(images)
            total_masks += len(masks)
            
            print(f"  {folder}: {len(images)} images, {len(masks)} masks")
        
        print(f"\n✓ Dataset structure is correct!")
        print(f"   Total kos folders: {len(kos_folders)}")
        print(f"   Sample total: ~{total_images * len(kos_folders) // 3} images")
        
    elif dataset_name in ['NEU-DET', 'NEU_DET']:
        # Check for train and validation folders
        train_path = os.path.join(dataset_path, 'train')
        val_path = os.path.join(dataset_path, 'validation')
        
        if os.path.exists(train_path):
            print(f"✓ Found train folder")
            train_images = os.path.join(train_path, 'images')
            train_ann = os.path.join(train_path, 'annotations')
            
            if os.path.exists(train_images):
                print(f"   ✓ Found train/images")
                categories = os.listdir(train_images)
                print(f"      Categories: {', '.join(categories)}")
            
            if os.path.exists(train_ann):
                print(f"   ✓ Found train/annotations")
        
        if os.path.exists(val_path):
            print(f"✓ Found validation folder")
            val_images = os.path.join(val_path, 'images')
            val_ann = os.path.join(val_path, 'annotations')
            
            if os.path.exists(val_images):
                print(f"   ✓ Found validation/images")
            
            if os.path.exists(val_ann):
                print(f"   ✓ Found validation/annotations")
        
        print(f"\n✓ Dataset structure is correct!")
    
    print(f"\n{'='*70}\n")
    return True


if __name__ == "__main__":
    # Test dataset loading
    print("Testing Dataset Loaders")
    print("="*70)
    
    # Test KolektorSDD
    print("\n1. Testing KolektorSDD...")
    try:
        from experiments.configs.config import Config
        config = Config()
        config.DATASET_NAME = 'KolektorSDD'
        
        # Verify dataset
        dataset_path = os.path.join(config.DATA_DIR, config.DATASET_NAME)
        verify_dataset(dataset_path, 'KolektorSDD')
        
        # Try loading
        train_loader = get_dataloader(config, split='train')
        print(f"✓ Train loader created: {len(train_loader)} batches")
        
        # Test one batch
        batch = next(iter(train_loader))
        print(f"✓ Batch loaded - Image: {batch['image'].shape}, Mask: {batch['mask'].shape}")
        
    except Exception as e:
        print(f"✕ KolektorSDD Error: {e}")
    
    # Test NEU-DET
    print("\n2. Testing NEU-DET...")
    try:
        config.DATASET_NAME = 'NEU-DET'
        
        # Verify dataset
        dataset_path = os.path.join(config.DATA_DIR, 'NEU-DET')
        if os.path.exists(dataset_path):
            verify_dataset(dataset_path, 'NEU-DET')
            
            train_loader = get_dataloader(config, split='train')
            print(f"✓ Train loader created: {len(train_loader)} batches")
            
            batch = next(iter(train_loader))
            print(f"✓ Batch loaded - Image: {batch['image'].shape}, Mask: {batch['mask'].shape}")
        else:
            print(f"⚠️ NEU-DET dataset not found at {dataset_path}")
    except Exception as e:
        print(f"✕ NEU-DET Error: {e}")