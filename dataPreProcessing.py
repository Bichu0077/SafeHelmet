import os
import sys
import numpy as np
import cv2
import albumentations as A
import shutil
from sklearn.model_selection import train_test_split

# Get the current directory and add it to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

def load_filtered_data():
    """Load filtered data from datacollection.py"""
    try:
        # Import the datacollection module
        import importlib.util
        spec = importlib.util.spec_from_file_location("datacollection", os.path.join(current_dir, "datacollection.py"))
        datacollection = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(datacollection)
        
        # Get the filtered data
        filtered_images, filtered_labels = datacollection.get_filtered_data()
        
        print(f"✅ Loaded {len(filtered_images)} images and {len(filtered_labels)} labels from datacollection.py")
        return filtered_images, filtered_labels
        
    except Exception as e:
        print(f"❌ Error loading data from datacollection.py: {e}")
        return [], []

# Load the filtered data
filtered_images, filtered_labels = load_filtered_data()

# Preprocessing function
def preprocess_image(image_path, target_size=(640, 640)):
    """Preprocess image for YOLO training"""
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"❌ Failed to load: {image_path}")
        return None
    img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0  # FP32 for YOLO compatibility

def setup_augmentation():
    """Setup augmentation pipeline for YOLO training"""
    transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Rotate(limit=30, p=0.5, interpolation=cv2.INTER_LINEAR),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=10, p=0.3),
        A.CLAHE(clip_limit=2.0, p=0.2),
        A.RandomResizedCrop(size=(640, 640), scale=(0.8, 1.0), ratio=(0.9, 1.1), p=0.3),
    ], bbox_params=A.BboxParams(format='yolo', min_visibility=0.4, label_fields=['class_labels']))
    return transform

def split_dataset(images, labels, test_size=0.2, random_state=42):
    """Split dataset into train and validation sets"""
    if len(images) != len(labels):
        raise ValueError("Number of images and labels must match")
    
    train_images, val_images, train_labels, val_labels = train_test_split(
        images, labels, test_size=test_size, random_state=random_state
    )
    
    print(f"Dataset split:")
    print(f"  Training: {len(train_images)} images")
    print(f"  Validation: {len(val_images)} images")
    
    return train_images, val_images, train_labels, val_labels

def create_yolo_dataset_structure():
    """Create YOLO dataset directory structure"""
    dataset_dir = os.path.join(current_dir, 'yolo_dataset')
    
    # Create directories
    dirs_to_create = [
        os.path.join(dataset_dir, 'images', 'train'),
        os.path.join(dataset_dir, 'images', 'val'),
        os.path.join(dataset_dir, 'labels', 'train'),
        os.path.join(dataset_dir, 'labels', 'val')
    ]
    
    for dir_path in dirs_to_create:
        os.makedirs(dir_path, exist_ok=True)
    
    print(f"✅ Created YOLO dataset structure at: {dataset_dir}")
    return dataset_dir

def create_dataset_yaml(dataset_dir):
    """Create YOLO dataset configuration file"""
    # PPE classes based on SH17 dataset
    classes = [
        'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 
        'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle'
    ]
    
    yaml_content = f"""# SafeHelmet PPE Detection Dataset
path: {dataset_dir.replace(os.sep, '/')}
train: images/train
val: images/val

# Number of classes
nc: {len(classes)}

# Class names
names: {classes}
"""
    
    yaml_path = os.path.join(dataset_dir, 'dataset.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"✅ Created dataset.yaml at: {yaml_path}")
    return yaml_path

def copy_files_to_yolo_structure(train_images, val_images, train_labels, val_labels, dataset_dir):
    """Copy files to YOLO dataset structure"""
    
    print("Copying files to YOLO structure...")
    
    # Copy training files
    for img_path, lbl_path in zip(train_images, train_labels):
        # Copy image
        img_name = os.path.basename(img_path)
        dst_img = os.path.join(dataset_dir, 'images', 'train', img_name)
        shutil.copy2(img_path, dst_img)
        
        # Copy label
        lbl_name = os.path.basename(lbl_path)
        dst_lbl = os.path.join(dataset_dir, 'labels', 'train', lbl_name)
        shutil.copy2(lbl_path, dst_lbl)
    
    # Copy validation files
    for img_path, lbl_path in zip(val_images, val_labels):
        # Copy image
        img_name = os.path.basename(img_path)
        dst_img = os.path.join(dataset_dir, 'images', 'val', img_name)
        shutil.copy2(img_path, dst_img)
        
        # Copy label
        lbl_name = os.path.basename(lbl_path)
        dst_lbl = os.path.join(dataset_dir, 'labels', 'val', lbl_name)
        shutil.copy2(lbl_path, dst_lbl)
    
    print(f"✅ Copied {len(train_images)} training and {len(val_images)} validation files")

def test_augmentation_sample(filtered_images, filtered_labels, transform):
    """Test augmentation on a sample image"""
    if not filtered_images:
        print("❌ No images available for testing")
        return False
    
    sample_img_path = filtered_images[0]
    sample_label_path = filtered_labels[0]
    
    if not (os.path.exists(sample_img_path) and os.path.exists(sample_label_path)):
        print("⚠️ Sample files don't exist")
        return False
    
    img = cv2.imread(sample_img_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"❌ Failed to load image: {sample_img_path}")
        return False
    
    # Read labels
    with open(sample_label_path, 'r') as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    
    bboxes, class_labels = [], []
    for line in lines:
        parts = line.split()
        if len(parts) >= 5:
            cls, *coords = parts
            if cls.isdigit():
                class_labels.append(int(cls))
                bboxes.append([float(x) for x in coords])
    
    if not bboxes:
        print("⚠️ No valid bounding boxes found")
        return False
    
    try:
        augmented = transform(image=img, bboxes=bboxes, class_labels=class_labels)
        
        # Save augmented sample
        output_dir = os.path.join(current_dir, 'preprocessed')
        os.makedirs(output_dir, exist_ok=True)
        
        out_img_path = os.path.join(output_dir, 'sample_augmented.jpg')
        out_label_path = os.path.join(output_dir, 'sample_augmented.txt')
        
        cv2.imwrite(out_img_path, augmented['image'])
        with open(out_label_path, 'w') as f:
            for cls, box in zip(augmented['class_labels'], augmented['bboxes']):
                f.write(f"{cls} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n")
        
        print(f"✅ Augmented sample saved to {out_img_path}")
        return True
        
    except Exception as e:
        print(f"❌ Error during augmentation: {e}")
        return False

def main():
    """Main preprocessing pipeline"""
    print("🚀 Starting PPE Detection Data Preprocessing Pipeline")
    print("=" * 60)
    
    # Check if we have data
    if not filtered_images or not filtered_labels:
        print("❌ No data found. Please run datacollection.py first.")
        return
    
    # Setup augmentation
    print("Step 1: Setting up augmentation pipeline...")
    transform = setup_augmentation()
    
    # Test augmentation on sample
    print("Step 2: Testing augmentation on sample...")
    test_augmentation_sample(filtered_images, filtered_labels, transform)
    
    # Split dataset
    print("Step 3: Splitting dataset...")
    train_images, val_images, train_labels, val_labels = split_dataset(filtered_images, filtered_labels)
    
    # Create YOLO dataset structure
    print("Step 4: Creating YOLO dataset structure...")
    dataset_dir = create_yolo_dataset_structure()
    
    # Create dataset.yaml
    print("Step 5: Creating dataset configuration...")
    yaml_path = create_dataset_yaml(dataset_dir)
    
    # Copy files to YOLO structure
    print("Step 6: Copying files to YOLO structure...")
    copy_files_to_yolo_structure(train_images, val_images, train_labels, val_labels, dataset_dir)
    
    print("\n" + "=" * 60)
    print("🎉 Preprocessing Complete!")
    print(f"📁 Dataset ready at: {dataset_dir}")
    print(f"📋 Configuration file: {yaml_path}")
    print("\n🚀 Next steps for YOLO training:")
    print("1. Install ultralytics: pip install ultralytics")
    print("2. Train your model:")
    print("   from ultralytics import YOLO")
    print("   model = YOLO('yolov8n.pt')")
    print(f"   model.train(data='{yaml_path}', epochs=100, imgsz=640)")
    print("=" * 60)

# Run the pipeline if this script is executed directly
if __name__ == "__main__":
    main()
else:
    # If imported, just run the sample test for backward compatibility
    if filtered_images and filtered_labels:
        print("Running sample augmentation test...")
        transform = setup_augmentation()
        test_augmentation_sample(filtered_images, filtered_labels, transform)