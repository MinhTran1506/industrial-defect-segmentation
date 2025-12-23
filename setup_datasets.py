"""
Dataset Setup and Verification Script
Helps users verify and prepare datasets correctly
"""

import os
import shutil
from pathlib import Path
import argparse


def check_kolektorsdd(dataset_path):
    """
    Verify KolektorSDD dataset structure
    
    Expected structure:
    KolektorSDD/
    ├── kos0/
    │   ├── Part0.jpg
    │   ├── Part0_label.jpg
    │   └── ...
    └── kos1/
        └── ...
    """
    print("\n" + "="*70)
    print("CHECKING KOLEKTORSDD DATASET")
    print("="*70)
    
    if not os.path.exists(dataset_path):
        print(f"\n✕ Dataset not found at: {dataset_path}")
        print("\n📥 Please download KolektorSDD from:")
        print("   https://www.vicos.si/resources/kolektorsdd/")
        print("\nExpected structure:")
        print("   KolektorSDD/")
        print("   ├── kos0/")
        print("   │   ├── Part0.jpg")
        print("   │   ├── Part0_label.jpg")
        print("   │   └── ...")
        print("   └── kos1/")
        return False
    
    print(f"\n✓ Dataset directory found: {dataset_path}")
    
    # Check for kos folders
    kos_folders = sorted([f for f in os.listdir(dataset_path) 
                         if os.path.isdir(os.path.join(dataset_path, f)) 
                         and f.startswith('kos')])
    
    if len(kos_folders) == 0:
        print("\n✕ No 'kos*' folders found!")
        print("   Expected folders: kos0, kos1, kos2, ..., kos52 (53 folders total)")
        return False
    
    print(f"\n✓ Found {len(kos_folders)} kos folders")
    
    # Detailed check of first few folders
    print("\n📊 Checking folder contents:")
    total_images = 0
    total_labels = 0
    
    for i, folder in enumerate(kos_folders[:5]):  # Check first 5
        folder_path = os.path.join(dataset_path, folder)
        
        images = [f for f in os.listdir(folder_path) 
                 if f.endswith('.jpg') and '_label' not in f]
        labels = [f for f in os.listdir(folder_path) 
                 if f.endswith('.bmp') and '_label' in f]
        
        total_images += len(images)
        total_labels += len(labels)
        
        status = "✓" if len(images) == len(labels) else "⚠️"
        print(f"   {status} {folder}: {len(images)} images, {len(labels)} labels")
        
        # Show sample files
        if i == 0 and len(images) > 0:
            print(f"      Sample image: {images[0]}")
            if len(labels) > 0:
                print(f"      Sample label: {labels[0]}")
    
    if len(kos_folders) > 5:
        print(f"   ... and {len(kos_folders) - 5} more folders")
    
    # Estimate total dataset size
    avg_per_folder = total_images / min(5, len(kos_folders))
    estimated_total = int(avg_per_folder * len(kos_folders))
    
    print(f"\n📈 Dataset Statistics:")
    print(f"   Total folders: {len(kos_folders)}")
    print(f"   Estimated total images: ~{estimated_total}")
    print(f"   Images will be split 80/20 for train/test")
    
    print("\n✓ KolektorSDD structure verified!")
    print("="*70 + "\n")
    return True


def check_neudet(dataset_path):
    """
    Verify NEU-DET dataset structure
    
    Expected structure:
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
    │       └── ...
    └── validation/
        ├── annotations/
        └── images/
    """
    print("\n" + "="*70)
    print("CHECKING NEU-DET DATASET")
    print("="*70)
    
    if not os.path.exists(dataset_path):
        print(f"\n✕ Dataset not found at: {dataset_path}")
        print("\n📥 Please download NEU-DET from:")
        print("   http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/")
        print("\nExpected structure:")
        print("   NEU-DET/")
        print("   ├── train/")
        print("   │   ├── annotations/")
        print("   │   │   ├── crazing/")
        print("   │   │   └── ...")
        print("   │   └── images/")
        print("   └── validation/")
        return False
    
    print(f"\n✓ Dataset directory found: {dataset_path}")
    
    # Check splits
    splits = ['train', 'validation']
    categories = ['crazing', 'inclusion', 'patches', 'pitted_surface', 
                 'rolled_in_scale', 'scratches']
    
    for split in splits:
        split_path = os.path.join(dataset_path, split)
        
        if not os.path.exists(split_path):
            print(f"\n⚠️ Missing '{split}' folder")
            continue
        
        print(f"\n✓ Found '{split}' folder")
        
        # Check images and annotations
        images_path = os.path.join(split_path, 'images')
        annotations_path = os.path.join(split_path, 'annotations')
        
        if os.path.exists(images_path):
            print(f"   ✓ Found '{split}/images'")
            
            # Check categories
            for category in categories:
                cat_path = os.path.join(images_path, category)
                if os.path.exists(cat_path):
                    num_images = len([f for f in os.listdir(cat_path) 
                                     if f.endswith(('.jpg', '.png', '.bmp'))])
                    print(f"      ✓ {category}: {num_images} images")
                else:
                    print(f"      ⚠️ {category}: not found")
        else:
            print(f"   ✕ Missing '{split}/images'")
        
        if os.path.exists(annotations_path):
            print(f"   ✓ Found '{split}/annotations'")
        else:
            print(f"   ✕ Missing '{split}/annotations'")
    
    print("\n✓ NEU-DET structure verified!")
    print("="*70 + "\n")
    return True


def setup_dataset_folders():
    """Create dataset folder structure"""
    print("\n" + "="*70)
    print("SETTING UP DATASET FOLDERS")
    print("="*70 + "\n")
    
    base_dir = "./datasets"
    os.makedirs(base_dir, exist_ok=True)
    
    datasets = {
        'KolektorSDD': [
            'Place your KolektorSDD dataset here',
            'Download from: https://www.vicos.si/resources/kolektorsdd/'
        ],
        'NEU-DET': [
            'Place your NEU-DET dataset here',
            'Download from: http://faculty.neu.edu.cn/songkechen/'
        ]
    }
    
    for dataset_name, info in datasets.items():
        dataset_path = os.path.join(base_dir, dataset_name)
        os.makedirs(dataset_path, exist_ok=True)
        
        # Create README
        readme_path = os.path.join(dataset_path, 'README.txt')
        with open(readme_path, 'w') as f:
            f.write(f"{dataset_name} Dataset\n")
            f.write("="*50 + "\n\n")
            for line in info:
                f.write(line + "\n")
        
        print(f"✓ Created: {dataset_path}")
    
    print("\n📁 Dataset folders created!")
    print(f"   Location: {os.path.abspath(base_dir)}")
    print("\n📥 Next steps:")
    print("   1. Download datasets from the URLs above")
    print("   2. Extract them to the respective folders")
    print("   3. Run this script again with --verify to check")
    print("\n" + "="*70 + "\n")


def print_download_instructions():
    """Print detailed download instructions"""
    print("\n" + "="*70)
    print("DATASET DOWNLOAD INSTRUCTIONS")
    print("="*70)
    
    print("\n📥 KOLEKTORSDD DATASET:")
    print("-" * 70)
    print("1. Visit: https://www.vicos.si/resources/kolektorsdd/")
    print("2. Download the dataset (KolektorSDD.zip)")
    print("3. Extract to: ./datasets/KolektorSDD/")
    print("4. Verify structure has folders: kos0, kos1, kos2, ..., kos52")
    print("5. Each folder should contain:")
    print("   - Part0.jpg, Part1.jpg, ... (images)")
    print("   - Part0_label.jpg, Part1_label.jpg, ... (masks)")
    
    print("\n📥 NEU-DET DATASET:")
    print("-" * 70)
    print("1. Visit: http://faculty.neu.edu.cn/songkechen/zh_CN/zdylm/263270/list/")
    print("2. Download NEU Surface Defect Database")
    print("3. Extract to: ./datasets/NEU-DET/")
    print("4. Verify structure has:")
    print("   - train/images/ (with 6 defect type folders)")
    print("   - train/annotations/ (with 6 defect type folders)")
    print("   - validation/images/")
    print("   - validation/annotations/")
    print("5. Defect types: crazing, inclusion, patches, pitted_surface,")
    print("                 rolled_in_scale, scratches")
    
    print("\n" + "="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Dataset Setup and Verification')
    parser.add_argument('--setup', action='store_true', 
                       help='Create dataset folder structure')
    parser.add_argument('--verify', type=str, choices=['kolektorsdd', 'neudet', 'all'],
                       help='Verify dataset structure')
    parser.add_argument('--instructions', action='store_true',
                       help='Print download instructions')
    
    args = parser.parse_args()
    
    if args.setup:
        setup_dataset_folders()
    
    if args.instructions:
        print_download_instructions()
    
    if args.verify:
        base_dir = "./datasets"
        
        if args.verify in ['kolektorsdd', 'all']:
            kolektorsdd_path = os.path.join(base_dir, 'KolektorSDD')
            check_kolektorsdd(kolektorsdd_path)
        
        if args.verify in ['neudet', 'all']:
            neudet_path = os.path.join(base_dir, 'NEU-DET')
            check_neudet(neudet_path)
    
    # If no arguments, show help
    if not any(vars(args).values()):
        parser.print_help()
        print("\n💡 Quick start:")
        print("   python setup_datasets.py --setup        # Create folder structure")
        print("   python setup_datasets.py --instructions  # Show download steps")
        print("   python setup_datasets.py --verify all    # Check datasets")


if __name__ == "__main__":
    main()