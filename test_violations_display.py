#!/usr/bin/env python3
"""
Simple test script to demonstrate violations-only label display
"""

import torch
import cv2
import numpy as np
import os
from ultralytics import YOLO
import sys

class ViolationDisplayTester:
    def __init__(self):
        self.model = None
        self.class_names = {
            0: 'Hardhat', 1: 'Mask', 2: 'NO-Hardhat', 3: 'NO-Mask', 4: 'NO-Safety Vest',
            5: 'Person', 6: 'Safety Cone', 7: 'Safety Vest', 8: 'machinery', 9: 'vehicle',
            10: 'helmet', 11: 'tools', 12: 'safety-suit', 13: 'construction', 
            14: 'environment', 15: 'worker', 16: 'protective gear'
        }
        
        # Safety categories
        self.safety_violations = ['NO-Hardhat', 'NO-Mask', 'NO-Safety Vest']
        self.safety_equipment = ['Hardhat', 'Mask', 'Safety Vest', 'helmet', 'safety-suit']
        
    def load_model(self):
        """Load YOLO model with proper weights handling"""
        try:
            # Try different model files
            model_paths = ['model.pt', 'yolo11n.pt', 'yolov8s.pt']
            
            for model_path in model_paths:
                if os.path.exists(model_path):
                    try:
                        print(f"🔄 Attempting to load {model_path}...")
                        # Load with weights_only=False to handle older format
                        self.model = YOLO(model_path)
                        print(f"✅ Successfully loaded {model_path}")
                        return True
                    except Exception as e:
                        print(f"❌ Failed to load {model_path}: {str(e)}")
                        continue
            
            print("❌ No valid model file found")
            return False
            
        except Exception as e:
            print(f"❌ Model loading error: {str(e)}")
            return False
    
    def draw_detections(self, image, results):
        """Draw detection boxes - only violation labels for maximum visibility"""
        annotated_image = image.copy()
        
        # Collect all detections first
        all_detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.class_names.get(class_id, f'Class_{class_id}')
                    
                    all_detections.append({
                        'class': class_name,
                        'confidence': float(confidence),
                        'bbox': [x1, y1, x2, y2]
                    })
        
        # Filter violations for labeling
        violation_detections = [d for d in all_detections if d['class'] in self.safety_violations]
        
        # Draw all bounding boxes first (for context)
        for detection in all_detections:
            x1, y1, x2, y2 = detection['bbox']
            class_name = detection['class']
            
            if class_name in self.safety_violations:
                color = (0, 0, 255)  # Red for violations
                thickness = 8
            elif class_name in self.safety_equipment:
                color = (0, 255, 0)  # Green for safety equipment
                thickness = 4
            else:
                color = (0, 255, 255)  # Cyan for others
                thickness = 3
            
            # Draw bounding box
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, thickness)
            
            # Enhanced corner markers only for violations
            if class_name in self.safety_violations:
                corner_size = 40
                cv2.line(annotated_image, (x1, y1), (x1 + corner_size, y1), color, thickness + 4)
                cv2.line(annotated_image, (x1, y1), (x1, y1 + corner_size), color, thickness + 4)
                cv2.line(annotated_image, (x2, y2), (x2 - corner_size, y2), color, thickness + 4)
                cv2.line(annotated_image, (x2, y2), (x2, y2 - corner_size), color, thickness + 4)
                
                # Warning symbol in center
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                radius = min((x2 - x1), (y2 - y1)) // 8
                if radius > 15:
                    cv2.circle(annotated_image, (center_x, center_y), radius, (0, 0, 255), -1)
                    cv2.circle(annotated_image, (center_x, center_y), radius, (255, 255, 255), 4)
                    cv2.putText(annotated_image, "!", (center_x - radius//3, center_y + radius//2), 
                               cv2.FONT_HERSHEY_SIMPLEX, radius/20, (255, 255, 255), max(2, radius//8))
        
        # Add labels ONLY for violations
        used_positions = []
        for detection in violation_detections:
            x1, y1, x2, y2 = detection['bbox']
            class_name = detection['class']
            
            # Ultra-visible violation label
            label = f"🚨 VIOLATION: {class_name.upper()}"
            font_scale = 1.5
            font_thickness = 5
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)[0]
            
            # Find position (simplified for demo)
            padding = 25
            label_height = label_size[1] + 2 * padding
            
            # Try above, below, or stacked
            if y1 - label_height - 15 > 0:
                label_x, label_y = x1, y1 - label_height - 15
            elif y2 + label_height + 15 < annotated_image.shape[0]:
                label_x, label_y = x1, y2 + 15
            else:
                stack_offset = len(used_positions) * 90
                label_x, label_y = x1, max(0, y1 - label_height - stack_offset)
            
            used_positions.append((label_x, label_y, label_x + label_size[0] + 2*padding, label_y + label_height))
            
            # Triple-layer background for maximum visibility
            cv2.rectangle(annotated_image, 
                         (label_x - 8, label_y - 8), 
                         (label_x + label_size[0] + 2*padding + 8, label_y + label_height + 8), 
                         (0, 0, 0), -1)  # Black shadow
            
            cv2.rectangle(annotated_image, 
                         (label_x - 3, label_y - 3), 
                         (label_x + label_size[0] + 2*padding + 3, label_y + label_height + 3), 
                         (255, 255, 255), -1)  # White border
            
            cv2.rectangle(annotated_image, 
                         (label_x, label_y), 
                         (label_x + label_size[0] + 2*padding, label_y + label_height), 
                         (0, 0, 255), -1)  # Red background
            
            # Ultra-thick border
            cv2.rectangle(annotated_image, 
                         (label_x, label_y), 
                         (label_x + label_size[0] + 2*padding, label_y + label_height), 
                         (0, 0, 0), 8)
            
            # Text with shadow
            text_x = label_x + padding
            text_y = label_y + label_size[1] + padding - 8
            
            # Shadow
            cv2.putText(annotated_image, label, 
                       (text_x + 4, text_y + 4), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, 
                       (0, 0, 0), font_thickness + 4)
            
            # Main text
            cv2.putText(annotated_image, label, 
                       (text_x, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, 
                       (255, 255, 255), font_thickness)
        
        return annotated_image
    
    def test_image(self, image_path):
        """Test single image"""
        if not os.path.exists(image_path):
            print(f"❌ Image not found: {image_path}")
            return False
        
        print(f"🔍 Testing image: {image_path}")
        
        # Load and process image
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Failed to load image: {image_path}")
            return False
        
        # Run detection
        results = self.model(image, conf=0.3)
        
        # Draw results
        annotated_image = self.draw_detections(image, results)
        
        # Count violations
        violations = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.class_names.get(class_id, f'Class_{class_id}')
                    if class_name in self.safety_violations:
                        confidence = box.conf[0].cpu().numpy()
                        violations.append(f"{class_name} ({confidence:.2f})")
        
        # Safety assessment
        is_safe = len(violations) == 0
        status = "✅ SAFE" if is_safe else "🚨 UNSAFE"
        
        print(f"📊 Results: {status}")
        if violations:
            print(f"⚠️  Violations found: {', '.join(violations)}")
        else:
            print("✅ No violations detected")
        
        # Display result
        window_name = f"Violations Test - {os.path.basename(image_path)} - {status}"
        cv2.imshow(window_name, annotated_image)
        
        print("\n🎮 Controls:")
        print("  SPACE = Next image")
        print("  ESC = Exit")
        
        key = cv2.waitKey(0) & 0xFF
        cv2.destroyAllWindows()
        
        return key != 27  # Continue if not ESC
    
    def run_test(self):
        """Run the violation display test"""
        print("🦺 SafeHelmet - Violations Display Tester")
        print("=" * 50)
        
        if not self.load_model():
            return
        
        # Find test images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        test_images = []
        
        # Check common image locations
        search_dirs = ['.', 'yolo_dataset/images/train', 'yolo_dataset/images/val']
        
        for search_dir in search_dirs:
            if os.path.exists(search_dir):
                for file in os.listdir(search_dir)[:5]:  # Limit to 5 images per dir
                    if any(file.lower().endswith(ext) for ext in image_extensions):
                        test_images.append(os.path.join(search_dir, file))
        
        if not test_images:
            print("❌ No test images found")
            return
        
        print(f"📁 Found {len(test_images)} test images")
        print("\n🎯 Testing violations-only label system...")
        print("📝 Only VIOLATIONS will show text labels")
        print("🎨 All detections show colored boxes:")
        print("   🔴 Red thick = Violations")
        print("   🟢 Green = Safety equipment")
        print("   🔵 Cyan = Neutral detections")
        
        # Test each image
        for i, image_path in enumerate(test_images, 1):
            print(f"\n📷 Testing image {i}/{len(test_images)}")
            
            if not self.test_image(image_path):
                break
        
        print("\n✅ Test complete!")

if __name__ == "__main__":
    tester = ViolationDisplayTester()
    tester.run_test()