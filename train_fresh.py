"""
Fresh PPE Training Script - No Resume, 17 Classes
Forces fresh training with correct class count
"""

import os
import torch
from ultralytics import YOLO
import time
from datetime import datetime

def main():
    print("🚀 Starting Fresh PPE Training (17 Classes)")
    print("=" * 60)
    
    # Check CUDA
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = 'cpu'
        print("⚠️  Using CPU (CUDA not available)")
    
    # Dataset configuration
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_yaml = os.path.join(current_dir, 'yolo_dataset', 'dataset.yaml')
    
    if not os.path.exists(dataset_yaml):
        print(f"❌ Dataset not found: {dataset_yaml}")
        return
    
    # Load fresh model (no checkpoint resume)
    model = YOLO('yolov8s.pt')  # Fresh YOLOv8 Small
    print("✅ Loaded fresh YOLOv8s model")
    
    # Training configuration
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"SafeHelmet_PPE_yolov8s_17classes_{timestamp}"
    
    print(f"📂 Training run: {run_name}")
    print(f"📊 Dataset: {dataset_yaml}")
    print(f"🎯 Device: {device}")
    print("🔥 Starting training...")
    
    start_time = time.time()
    
    try:
        # Start fresh training
        results = model.train(
            data=dataset_yaml,
            epochs=150,
            batch=8,  # Conservative for 4GB GPU
            imgsz=640,
            patience=50,
            save_period=10,
            workers=4,
            optimizer='AdamW',
            lr0=0.001,
            lrf=0.01,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            name=run_name,
            project='runs/detect',
            exist_ok=True,
            pretrained=True,
            verbose=True,
            seed=42,
            device=device,
            amp=True,  # Automatic Mixed Precision
            resume=False,  # Force fresh training
        )
        
        training_time = time.time() - start_time
        print(f"✅ Training completed in {training_time/3600:.2f} hours")
        
        # Show results
        best_model = f"runs/detect/{run_name}/weights/best.pt"
        print(f"🏆 Best model: {best_model}")
        print(f"📈 Results: runs/detect/{run_name}/")
        
    except KeyboardInterrupt:
        print("⏹️  Training interrupted by user")
        print(f"💾 Checkpoint: runs/detect/{run_name}/weights/last.pt")
    except Exception as e:
        print(f"❌ Training failed: {e}")
        raise

if __name__ == "__main__":
    main()