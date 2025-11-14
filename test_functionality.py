"""
SafeHelmet PPE Detection - Comprehensive Testing Script
Tests both image and video analysis functionality with detailed reports
"""

import os
import cv2
import numpy as np
import time
import json
from datetime import datetime
from ultralytics import YOLO
from typing import List, Dict, Tuple
import argparse
import glob

class PPETestSuite:
    """Comprehensive test suite for PPE detection functionality"""
    
    def __init__(self, model_path: str = None):
        """Initialize test suite with model"""
        self.model_path = self.find_model(model_path)
        self.model = None
        self.test_results = []
        self.class_names = [
            'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 
            'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle', 
            'hands', 'helmet', 'person-with-helmet', 'safety-suit', 'shoes', 
            'tools', 'other'
        ]
        
        # Define safety-critical classes
        self.safety_violations = ['NO-Hardhat', 'NO-Mask', 'NO-Safety Vest']
        self.safety_equipment = ['Hardhat', 'Mask', 'Safety Vest', 'helmet', 'safety-suit']
        
        # Test configuration
        self.test_config = {
            'confidence_threshold': 0.25,
            'test_image_sizes': [(640, 480), (1280, 720), (1920, 1080)],
            'test_video_lengths': [5, 30, 120],  # seconds
            'batch_sizes': [1, 4, 8]
        }
        
        # Create output directories
        self.output_dir = "test_results"
        self.images_dir = os.path.join(self.output_dir, "images")
        self.videos_dir = os.path.join(self.output_dir, "videos")
        self.reports_dir = os.path.join(self.output_dir, "reports")
        
        for dir_path in [self.output_dir, self.images_dir, self.videos_dir, self.reports_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        self.load_model()
    
    def find_model(self, model_path: str = None) -> str:
        """Find available model file"""
        if model_path and os.path.exists(model_path):
            return model_path
        
        model_paths = [
            "runs/detect/SafeHelmet_PPE_yolov8s_17classes_20251105_114818/weights/best.pt",
            "model.pt",
            "best.pt",
            "yolo11n.pt",
            "yolov8s.pt"
        ]
        
        for path in model_paths:
            if os.path.exists(path):
                return path
        
        raise FileNotFoundError("No model file found!")
    
    def load_model(self) -> bool:
        """Load YOLO model"""
        try:
            print(f"Loading model: {self.model_path}")
            self.model = YOLO(self.model_path)
            print("✅ Model loaded successfully")
            return True
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            return False
    
    def create_test_image(self, size: Tuple[int, int], scenario: str) -> np.ndarray:
        """Create synthetic test images for different scenarios"""
        width, height = size
        image = np.random.randint(50, 200, (height, width, 3), dtype=np.uint8)
        
        # Add different scenarios
        if scenario == "construction_site":
            # Add construction-like colors and patterns
            cv2.rectangle(image, (50, 50), (width-50, height-50), (139, 69, 19), -1)  # Brown background
            cv2.circle(image, (width//2, height//2), 100, (255, 255, 0), -1)  # Yellow helmet area
            
        elif scenario == "worker_with_ppe":
            # Simulate worker with PPE
            cv2.rectangle(image, (width//4, height//4), (3*width//4, 3*height//4), (0, 255, 0), 5)  # Green PPE
            cv2.putText(image, "WORKER WITH PPE", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
        elif scenario == "worker_without_ppe":
            # Simulate worker without PPE
            cv2.rectangle(image, (width//4, height//4), (3*width//4, 3*height//4), (0, 0, 255), 5)  # Red violation
            cv2.putText(image, "NO PPE VIOLATION", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
        elif scenario == "mixed_scenario":
            # Mixed scenario with both safe and unsafe workers
            cv2.rectangle(image, (50, 50), (width//2-25, height-50), (0, 255, 0), 3)  # Safe worker
            cv2.rectangle(image, (width//2+25, 50), (width-50, height-50), (0, 0, 255), 3)  # Unsafe worker
            cv2.putText(image, "MIXED", (width//2-50, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        return image
    
    def test_image_analysis(self, test_images: List[str] = None) -> Dict:
        """Test image analysis functionality"""
        print("\n🖼️ Testing Image Analysis Functionality")
        print("=" * 50)
        
        test_results = {
            'test_type': 'image_analysis',
            'timestamp': datetime.now().isoformat(),
            'model_path': self.model_path,
            'tests': []
        }
        
        # Test with real images if provided
        if test_images:
            for img_path in test_images:
                if os.path.exists(img_path):
                    result = self._test_single_image(img_path, "real_image")
                    test_results['tests'].append(result)
        
        # Test with synthetic images for different scenarios
        scenarios = ["construction_site", "worker_with_ppe", "worker_without_ppe", "mixed_scenario"]
        
        for scenario in scenarios:
            for size in self.test_config['test_image_sizes']:
                # Create test image
                test_image = self.create_test_image(size, scenario)
                
                # Save test image
                img_filename = f"test_{scenario}_{size[0]}x{size[1]}.jpg"
                img_path = os.path.join(self.images_dir, img_filename)
                cv2.imwrite(img_path, test_image)
                
                # Test the image
                result = self._test_single_image(img_path, scenario)
                test_results['tests'].append(result)
        
        # Calculate summary statistics
        test_results['summary'] = self._calculate_image_test_summary(test_results['tests'])
        
        return test_results
    
    def _test_single_image(self, image_path: str, scenario: str) -> Dict:
        """Test detection on a single image"""
        print(f"Testing image: {os.path.basename(image_path)} (scenario: {scenario})")
        
        start_time = time.time()
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            return {
                'image_path': image_path,
                'scenario': scenario,
                'success': False,
                'error': 'Failed to load image'
            }
        
        try:
            # Run detection
            results = self.model(image, conf=self.test_config['confidence_threshold'])
            
            # Process results
            detections = []
            violations = []
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        class_name = self.class_names[class_id]
                        
                        detection = {
                            'class': class_name,
                            'confidence': float(confidence),
                            'bbox': [int(x1), int(y1), int(x2), int(y2)]
                        }
                        detections.append(detection)
                        
                        # Check for violations
                        if class_name in self.safety_violations:
                            violations.append(detection)
            
            # Draw annotations and save
            annotated_image = self._draw_detections(image, detections)
            annotated_path = os.path.join(self.images_dir, f"annotated_{os.path.basename(image_path)}")
            cv2.imwrite(annotated_path, annotated_image)
            
            processing_time = time.time() - start_time
            
            result = {
                'image_path': image_path,
                'annotated_path': annotated_path,
                'scenario': scenario,
                'success': True,
                'processing_time': processing_time,
                'image_size': image.shape,
                'total_detections': len(detections),
                'violations': len(violations),
                'detections': detections,
                'violation_details': violations,
                'safety_score': self._calculate_safety_score(violations, len(detections)),
                'is_safe': len(violations) == 0,  # Clear safety status
                'safety_status': 'SAFE' if len(violations) == 0 else 'UNSAFE'
            }
            
            # Enhanced safety status output
            safety_status = "SAFE ✅" if len(violations) == 0 else "UNSAFE 🚨"
            print(f"  {safety_status}: {len(detections)} detections, {len(violations)} violations, {processing_time:.3f}s")
            if len(violations) > 0:
                print(f"    ⚠️ VIOLATIONS DETECTED: {[v['class'] for v in violations]}")
            return result
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
            return {
                'image_path': image_path,
                'scenario': scenario,
                'success': False,
                'error': str(e)
            }
    
    def test_video_analysis(self, test_videos: List[str] = None) -> Dict:
        """Test video analysis functionality"""
        print("\n🎥 Testing Video Analysis Functionality")
        print("=" * 50)
        
        test_results = {
            'test_type': 'video_analysis',
            'timestamp': datetime.now().isoformat(),
            'model_path': self.model_path,
            'tests': []
        }
        
        # Test with real videos if provided
        if test_videos:
            for video_path in test_videos:
                if os.path.exists(video_path):
                    result = self._test_single_video(video_path, "real_video")
                    test_results['tests'].append(result)
        
        # Create and test synthetic videos
        for duration in [5, 15]:  # Shorter durations for testing
            video_path = self._create_test_video(duration)
            result = self._test_single_video(video_path, f"synthetic_{duration}s")
            test_results['tests'].append(result)
        
        # Calculate summary statistics
        test_results['summary'] = self._calculate_video_test_summary(test_results['tests'])
        
        return test_results
    
    def _create_test_video(self, duration: int) -> str:
        """Create synthetic test video"""
        print(f"Creating test video ({duration}s)...")
        
        video_path = os.path.join(self.videos_dir, f"test_video_{duration}s.mp4")
        
        # Video properties
        fps = 10
        frame_size = (640, 480)
        total_frames = duration * fps
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, fps, frame_size)
        
        scenarios = ["construction_site", "worker_with_ppe", "worker_without_ppe", "mixed_scenario"]
        
        for frame_idx in range(total_frames):
            # Cycle through scenarios
            scenario = scenarios[frame_idx % len(scenarios)]
            
            # Create frame
            frame = self.create_test_image(frame_size, scenario)
            
            # Add frame number and timestamp
            timestamp = frame_idx / fps
            cv2.putText(frame, f"Frame: {frame_idx}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Time: {timestamp:.1f}s", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            out.write(frame)
        
        out.release()
        print(f"  ✅ Created: {video_path}")
        return video_path
    
    def _test_single_video(self, video_path: str, scenario: str) -> Dict:
        """Test detection on a single video"""
        print(f"Testing video: {os.path.basename(video_path)} (scenario: {scenario})")
        
        start_time = time.time()
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {
                'video_path': video_path,
                'scenario': scenario,
                'success': False,
                'error': 'Failed to open video'
            }
        
        # Get video info
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        try:
            violation_snapshots = []
            frame_number = 0
            total_violations = 0
            total_detections = 0
            
            # Process every 5th frame for speed
            frame_skip = 5
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_number % frame_skip == 0:
                    # Run detection
                    results = self.model(frame, conf=self.test_config['confidence_threshold'])
                    
                    # Process results
                    detections = []
                    violations = []
                    
                    for result in results:
                        boxes = result.boxes
                        if boxes is not None:
                            for box in boxes:
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                                confidence = box.conf[0].cpu().numpy()
                                class_id = int(box.cls[0].cpu().numpy())
                                class_name = self.class_names[class_id]
                                
                                detection = {
                                    'class': class_name,
                                    'confidence': float(confidence),
                                    'bbox': [int(x1), int(y1), int(x2), int(y2)]
                                }
                                detections.append(detection)
                                
                                if class_name in self.safety_violations:
                                    violations.append(detection)
                    
                    total_detections += len(detections)
                    total_violations += len(violations)
                    
                    # Save violation snapshots
                    if violations:
                        annotated_frame = self._draw_detections(frame, detections)
                        snapshot_path = os.path.join(self.videos_dir, 
                                                   f"violation_frame_{frame_number}.jpg")
                        cv2.imwrite(snapshot_path, annotated_frame)
                        
                        violation_snapshots.append({
                            'frame_number': frame_number,
                            'timestamp': frame_number / fps,
                            'violations': violations,
                            'detections': detections,
                            'snapshot_path': snapshot_path
                        })
                
                frame_number += 1
            
            cap.release()
            processing_time = time.time() - start_time
            
            result = {
                'video_path': video_path,
                'scenario': scenario,
                'success': True,
                'processing_time': processing_time,
                'video_info': {
                    'fps': fps,
                    'total_frames': total_frames,
                    'duration': duration,
                    'processed_frames': frame_number // frame_skip
                },
                'total_detections': total_detections,
                'total_violations': total_violations,
                'violation_snapshots': len(violation_snapshots),
                'violation_details': violation_snapshots,
                'frames_per_second': frame_number / processing_time if processing_time > 0 else 0
            }
            
            print(f"  ✅ Success: {total_detections} detections, {total_violations} violations, "
                  f"{len(violation_snapshots)} snapshots, {processing_time:.3f}s")
            return result
            
        except Exception as e:
            cap.release()
            print(f"  ❌ Error: {e}")
            return {
                'video_path': video_path,
                'scenario': scenario,
                'success': False,
                'error': str(e)
            }
    
    def test_performance(self) -> Dict:
        """Test performance with different configurations"""
        print("\n⚡ Testing Performance")
        print("=" * 50)
        
        performance_results = {
            'test_type': 'performance',
            'timestamp': datetime.now().isoformat(),
            'tests': []
        }
        
        # Test different image sizes
        for size in self.test_config['test_image_sizes']:
            test_image = self.create_test_image(size, "mixed_scenario")
            
            # Run multiple iterations
            times = []
            for i in range(5):
                start_time = time.time()
                _ = self.model(test_image, conf=self.test_config['confidence_threshold'])
                processing_time = time.time() - start_time
                times.append(processing_time)
            
            avg_time = np.mean(times)
            std_time = np.std(times)
            
            performance_results['tests'].append({
                'test_name': f'image_size_{size[0]}x{size[1]}',
                'image_size': size,
                'iterations': 5,
                'avg_processing_time': avg_time,
                'std_processing_time': std_time,
                'min_time': min(times),
                'max_time': max(times),
                'fps_equivalent': 1.0 / avg_time if avg_time > 0 else float('inf')
            })
            
            print(f"  📏 {size[0]}x{size[1]}: {avg_time:.3f}±{std_time:.3f}s ({1.0/avg_time:.1f} FPS)")
        
        return performance_results
    
    def test_edge_cases(self) -> Dict:
        """Test edge cases and error handling"""
        print("\n🧪 Testing Edge Cases")
        print("=" * 50)
        
        edge_case_results = {
            'test_type': 'edge_cases',
            'timestamp': datetime.now().isoformat(),
            'tests': []
        }
        
        # Test 1: Empty image
        empty_image = np.zeros((480, 640, 3), dtype=np.uint8)
        result = self._test_edge_case("empty_image", empty_image)
        edge_case_results['tests'].append(result)
        
        # Test 2: Very bright image
        bright_image = np.ones((480, 640, 3), dtype=np.uint8) * 255
        result = self._test_edge_case("bright_image", bright_image)
        edge_case_results['tests'].append(result)
        
        # Test 3: Very dark image
        dark_image = np.ones((480, 640, 3), dtype=np.uint8) * 10
        result = self._test_edge_case("dark_image", dark_image)
        edge_case_results['tests'].append(result)
        
        # Test 4: Very small image
        small_image = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        result = self._test_edge_case("small_image", small_image)
        edge_case_results['tests'].append(result)
        
        # Test 5: Very large image
        large_image = np.random.randint(0, 255, (2160, 3840, 3), dtype=np.uint8)
        result = self._test_edge_case("large_image", large_image)
        edge_case_results['tests'].append(result)
        
        return edge_case_results
    
    def _test_edge_case(self, case_name: str, image: np.ndarray) -> Dict:
        """Test a specific edge case"""
        print(f"  Testing: {case_name} ({image.shape})")
        
        try:
            start_time = time.time()
            results = self.model(image, conf=self.test_config['confidence_threshold'])
            processing_time = time.time() - start_time
            
            # Count detections
            total_detections = 0
            for result in results:
                if result.boxes is not None:
                    total_detections += len(result.boxes)
            
            print(f"    ✅ Success: {total_detections} detections, {processing_time:.3f}s")
            
            return {
                'case_name': case_name,
                'image_shape': image.shape,
                'success': True,
                'processing_time': processing_time,
                'detections': total_detections
            }
            
        except Exception as e:
            print(f"    ❌ Error: {e}")
            return {
                'case_name': case_name,
                'image_shape': image.shape,
                'success': False,
                'error': str(e)
            }
    
    def _draw_detections(self, image: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """Draw detection boxes on image - only violation labels for maximum visibility"""
        annotated_image = image.copy()
        
        # Filter to only get violations for labeling
        violation_detections = [d for d in detections if d['class'] in self.safety_violations]
        
        # Keep track of used label positions to prevent overlaps
        used_positions = []
        
        # Draw all bounding boxes first (for context)
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            class_name = detection['class']
            
            # Draw bounding box with appropriate color but no label yet
            if class_name in self.safety_violations:
                color = (0, 0, 255)  # Red for violations
                thickness = 8  # Extra thick for violations
            elif class_name in self.safety_equipment:
                color = (0, 255, 0)  # Green for safety equipment
                thickness = 3
            else:
                color = (0, 255, 255)  # Cyan for others
                thickness = 2
            
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, thickness)
            
            # Add enhanced corner markers only for violations
            if class_name in self.safety_violations:
                corner_size = 40
                cv2.line(annotated_image, (x1, y1), (x1 + corner_size, y1), color, thickness + 4)
                cv2.line(annotated_image, (x1, y1), (x1, y1 + corner_size), color, thickness + 4)
                cv2.line(annotated_image, (x2, y2), (x2 - corner_size, y2), color, thickness + 4)
                cv2.line(annotated_image, (x2, y2), (x2, y2 - corner_size), color, thickness + 4)
                
                # Add warning symbol overlay
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                warning_radius = min((x2 - x1), (y2 - y1)) // 8
                if warning_radius > 15:
                    cv2.circle(annotated_image, (center_x, center_y), warning_radius, (0, 0, 255), -1)
                    cv2.circle(annotated_image, (center_x, center_y), warning_radius, (255, 255, 255), 4)
                    cv2.putText(annotated_image, "!", (center_x - warning_radius//3, center_y + warning_radius//2), 
                               cv2.FONT_HERSHEY_SIMPLEX, warning_radius/20, (255, 255, 255), max(2, warning_radius//8))
        
        # Now add labels ONLY for violations with maximum visibility
        for detection in violation_detections:
            x1, y1, x2, y2 = detection['bbox']
            class_name = detection['class']
            confidence = detection['confidence']
            
            # Enhanced label for violations only
            label = f"🚨 VIOLATION: {class_name.upper()}"
            font_scale = 1.4  # Much larger font
            font_thickness = 4  # Thicker text
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)[0]
            
            # Find non-overlapping position for label
            padding = 20  # More padding
            label_height = label_size[1] + 2 * padding
            
            # Try different positions to avoid overlaps
            positions_to_try = [
                (x1, y1 - label_height - 10),  # Above box with gap
                (x1, y2 + 15),  # Below box with gap
                (x2 - label_size[0] - 2*padding, y1 - label_height - 10),  # Above-right
                (x2 - label_size[0] - 2*padding, y2 + 15),  # Below-right
                (max(0, x1 - label_size[0] - 2*padding - 10), y1),  # Left of box
                (min(annotated_image.shape[1] - label_size[0] - 2*padding, x2 + 10), y1),  # Right of box
                (x1 + 10, y1 + 40),  # Inside box, top
                (x1 + 10, y2 - 60),  # Inside box, bottom
            ]
            
            # Find the best position that doesn't overlap
            best_position = None
            for pos_x, pos_y in positions_to_try:
                # Check bounds
                if (pos_x >= 0 and pos_y >= 0 and 
                    pos_x + label_size[0] + 2*padding < annotated_image.shape[1] and
                    pos_y + label_height < annotated_image.shape[0]):
                    
                    # Check for overlaps with existing labels
                    label_rect = (pos_x, pos_y, pos_x + label_size[0] + 2*padding, pos_y + label_height)
                    
                    overlap = False
                    for used_rect in used_positions:
                        if (label_rect[0] < used_rect[2] and label_rect[2] > used_rect[0] and
                            label_rect[1] < used_rect[3] and label_rect[3] > used_rect[1]):
                            overlap = True
                            break
                    
                    if not overlap:
                        best_position = (pos_x, pos_y)
                        used_positions.append(label_rect)
                        break
            
            # If no good position found, use stacked position
            if best_position is None:
                stack_offset = len(used_positions) * 80  # Larger stack spacing
                best_position = (x1, max(0, y1 - label_height - stack_offset))
                label_rect = (best_position[0], best_position[1], 
                             best_position[0] + label_size[0] + 2*padding, 
                             best_position[1] + label_height)
                used_positions.append(label_rect)
            
            label_x, label_y = best_position
            
            # Draw highly visible label background
            # Triple layer background for maximum visibility
            cv2.rectangle(annotated_image, 
                         (label_x - 5, label_y - 5), 
                         (label_x + label_size[0] + 2*padding + 5, label_y + label_height + 5), 
                         (0, 0, 0), -1)  # Black outer layer
            
            cv2.rectangle(annotated_image, 
                         (label_x, label_y), 
                         (label_x + label_size[0] + 2*padding, label_y + label_height), 
                         (255, 255, 255), -1)  # White middle layer
            
            cv2.rectangle(annotated_image, 
                         (label_x + 3, label_y + 3), 
                         (label_x + label_size[0] + 2*padding - 3, label_y + label_height - 3), 
                         (0, 0, 255), -1)  # Red inner layer
            
            # Draw ultra-thick border
            cv2.rectangle(annotated_image, 
                         (label_x, label_y), 
                         (label_x + label_size[0] + 2*padding, label_y + label_height), 
                         (0, 0, 0), 6)
            
            # Draw label text with shadow effect
            text_x = label_x + padding
            text_y = label_y + label_size[1] + padding - 5
            
            # Text shadow
            cv2.putText(annotated_image, label, 
                       (text_x + 2, text_y + 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, 
                       (0, 0, 0), font_thickness + 2)
            
            # Main text
            cv2.putText(annotated_image, label, 
                       (text_x, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, 
                       (255, 255, 255), font_thickness)
        
        return annotated_image
    
    def _calculate_safety_score(self, violations: List[Dict], total_detections: int) -> float:
        """Calculate safety score - any violation makes it unsafe (0 score)"""
        if len(violations) > 0:
            return 0.0  # Any violation = unsafe
        return 100.0  # No violations = safe
    
    def _calculate_image_test_summary(self, tests: List[Dict]) -> Dict:
        """Calculate summary statistics for image tests"""
        successful_tests = [t for t in tests if t.get('success', False)]
        
        if not successful_tests:
            return {'total_tests': len(tests), 'successful_tests': 0}
        
        return {
            'total_tests': len(tests),
            'successful_tests': len(successful_tests),
            'success_rate': len(successful_tests) / len(tests) * 100,
            'avg_processing_time': np.mean([t['processing_time'] for t in successful_tests]),
            'total_detections': sum(t['total_detections'] for t in successful_tests),
            'total_violations': sum(t['violations'] for t in successful_tests),
            'avg_safety_score': np.mean([t['safety_score'] for t in successful_tests])
        }
    
    def _calculate_video_test_summary(self, tests: List[Dict]) -> Dict:
        """Calculate summary statistics for video tests"""
        successful_tests = [t for t in tests if t.get('success', False)]
        
        if not successful_tests:
            return {'total_tests': len(tests), 'successful_tests': 0}
        
        return {
            'total_tests': len(tests),
            'successful_tests': len(successful_tests),
            'success_rate': len(successful_tests) / len(tests) * 100,
            'avg_processing_time': np.mean([t['processing_time'] for t in successful_tests]),
            'total_detections': sum(t['total_detections'] for t in successful_tests),
            'total_violations': sum(t['total_violations'] for t in successful_tests),
            'avg_fps': np.mean([t['frames_per_second'] for t in successful_tests])
        }
    
    def run_comprehensive_test(self, test_images: List[str] = None, 
                              test_videos: List[str] = None) -> Dict:
        """Run comprehensive test suite"""
        print("🦺 SafeHelmet PPE Detection - Comprehensive Test Suite")
        print("=" * 60)
        print(f"Model: {self.model_path}")
        print(f"Test started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print()
        
        comprehensive_results = {
            'test_suite': 'comprehensive',
            'timestamp': datetime.now().isoformat(),
            'model_path': self.model_path,
            'test_config': self.test_config,
            'results': {}
        }
        
        # Run all test categories
        try:
            # Image analysis tests
            comprehensive_results['results']['image_analysis'] = self.test_image_analysis(test_images)
            
            # Video analysis tests
            comprehensive_results['results']['video_analysis'] = self.test_video_analysis(test_videos)
            
            # Performance tests
            comprehensive_results['results']['performance'] = self.test_performance()
            
            # Edge case tests
            comprehensive_results['results']['edge_cases'] = self.test_edge_cases()
            
            # Generate comprehensive report
            self.generate_comprehensive_report(comprehensive_results)
            
            print("\\n✅ All tests completed successfully!")
            print(f"📁 Results saved to: {self.output_dir}")
            
        except Exception as e:
            print(f"\\n❌ Test suite failed: {e}")
            comprehensive_results['error'] = str(e)
        
        return comprehensive_results
    
    def generate_comprehensive_report(self, results: Dict):
        """Generate comprehensive test report"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # JSON report
        json_report_path = os.path.join(self.reports_dir, f"test_report_{timestamp}.json")
        with open(json_report_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # HTML report
        html_report_path = os.path.join(self.reports_dir, f"test_report_{timestamp}.html")
        self._generate_html_report(results, html_report_path)
        
        # Text report
        text_report_path = os.path.join(self.reports_dir, f"test_report_{timestamp}.txt")
        self._generate_text_report(results, text_report_path)
        
        print("\\n📊 Reports generated:")
        print(f"  JSON: {json_report_path}")
        print(f"  HTML: {html_report_path}")
        print(f"  Text: {text_report_path}")
    
    def _generate_html_report(self, results: Dict, output_path: str):
        """Generate HTML test report"""
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>SafeHelmet PPE Detection Test Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .header {{ background-color: #f8f9fa; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 20px 0; }}
                .success {{ color: #28a745; }}
                .error {{ color: #dc3545; }}
                .warning {{ color: #ffc107; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>🦺 SafeHelmet PPE Detection Test Report</h1>
                <p><strong>Timestamp:</strong> {results['timestamp']}</p>
                <p><strong>Model:</strong> {results['model_path']}</p>
            </div>
        """
        
        # Add summary for each test category
        for category, category_results in results.get('results', {}).items():
            html_content += f"""
            <div class="section">
                <h2>{category.replace('_', ' ').title()}</h2>
            """
            
            if 'summary' in category_results:
                summary = category_results['summary']
                html_content += """
                <table>
                    <tr><th>Metric</th><th>Value</th></tr>
                """
                for key, value in summary.items():
                    html_content += f"<tr><td>{key.replace('_', ' ').title()}</td><td>{value}</td></tr>"
                html_content += "</table>"
            
            html_content += "</div>"
        
        html_content += """
        </body>
        </html>
        """
        
        with open(output_path, 'w') as f:
            f.write(html_content)
    
    def _generate_text_report(self, results: Dict, output_path: str):
        """Generate text test report"""
        report_lines = [
            "SafeHelmet PPE Detection - Comprehensive Test Report",
            "=" * 60,
            f"Timestamp: {results['timestamp']}",
            f"Model: {results['model_path']}",
            "",
            "TEST RESULTS SUMMARY:",
            "-" * 30
        ]
        
        for category, category_results in results.get('results', {}).items():
            report_lines.append(f"\\n{category.replace('_', ' ').title()}:")
            
            if 'summary' in category_results:
                summary = category_results['summary']
                for key, value in summary.items():
                    report_lines.append(f"  {key.replace('_', ' ').title()}: {value}")
        
        report_lines.extend([
            "",
            "=" * 60,
            "End of Report"
        ])
        
        with open(output_path, 'w') as f:
            f.write("\\n".join(report_lines))

def main():
    """Main function with command line interface"""
    parser = argparse.ArgumentParser(description='SafeHelmet PPE Detection Test Suite')
    parser.add_argument('--model', type=str, help='Path to model file')
    parser.add_argument('--images', nargs='*', help='Test image paths')
    parser.add_argument('--videos', nargs='*', help='Test video paths')
    parser.add_argument('--image-dir', type=str, help='Directory containing test images')
    parser.add_argument('--video-dir', type=str, help='Directory containing test videos')
    parser.add_argument('--test-type', choices=['image', 'video', 'performance', 'edge', 'all'], 
                       default='all', help='Type of test to run')
    
    args = parser.parse_args()
    
    try:
        # Initialize test suite
        test_suite = PPETestSuite(args.model)
        
        # Collect test files
        test_images = args.images or []
        test_videos = args.videos or []
        
        if args.image_dir and os.path.exists(args.image_dir):
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
            for ext in image_extensions:
                test_images.extend(glob.glob(os.path.join(args.image_dir, ext)))
        
        if args.video_dir and os.path.exists(args.video_dir):
            video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv']
            for ext in video_extensions:
                test_videos.extend(glob.glob(os.path.join(args.video_dir, ext)))
        
        # Run specified tests
        if args.test_type == 'all':
            _ = test_suite.run_comprehensive_test(test_images, test_videos)
        elif args.test_type == 'image':
            _ = test_suite.test_image_analysis(test_images)
        elif args.test_type == 'video':
            _ = test_suite.test_video_analysis(test_videos)
        elif args.test_type == 'performance':
            _ = test_suite.test_performance()
        elif args.test_type == 'edge':
            _ = test_suite.test_edge_cases()
        
        print("\\n🎉 Testing completed successfully!")
        
    except KeyboardInterrupt:
        print("\\n⚠️ Testing interrupted by user")
    except Exception as e:
        print(f"\\n❌ Testing failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()