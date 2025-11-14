"""
SafeHelmet PPE Detection - Utility Functions
Helper functions for the Streamlit application
"""

import cv2
import numpy as np
import os
from datetime import datetime
from typing import List, Dict, Tuple, Optional

class PPEUtils:
    """Utility class for PPE detection operations"""
    
    @staticmethod
    def resize_image(image: np.ndarray, max_size: int = 640) -> np.ndarray:
        """
        Resize image while maintaining aspect ratio
        
        Args:
            image: Input image
            max_size: Maximum dimension size
            
        Returns:
            Resized image
        """
        h, w = image.shape[:2]
        
        if max(h, w) <= max_size:
            return image
        
        if h > w:
            new_h = max_size
            new_w = int(w * (max_size / h))
        else:
            new_w = max_size
            new_h = int(h * (max_size / w))
        
        return cv2.resize(image, (new_w, new_h))
    
    @staticmethod
    def calculate_safety_score(violations: List[Dict], total_detections: int) -> float:
        """
        Calculate safety score based on violations
        
        Args:
            violations: List of violation detections
            total_detections: Total number of detections
            
        Returns:
            Safety score (0-100)
        """
        if total_detections == 0:
            return 100.0
        
        violation_penalty = len(violations) * 15  # 15% penalty per violation
        base_score = max(0, 100 - violation_penalty)
        
        # Additional penalty for multiple violations of same type
        violation_types = {}
        for violation in violations:
            v_type = violation['class']
            violation_types[v_type] = violation_types.get(v_type, 0) + 1
        
        # Extra penalty for repeated violations of same type
        repeat_penalty = sum(max(0, count - 1) * 5 for count in violation_types.values())
        
        return max(0, base_score - repeat_penalty)
    
    @staticmethod
    def filter_overlapping_detections(detections: List[Dict], iou_threshold: float = 0.5) -> List[Dict]:
        """
        Filter out overlapping detections using NMS
        
        Args:
            detections: List of detection dictionaries
            iou_threshold: IoU threshold for overlap
            
        Returns:
            Filtered detections
        """
        if len(detections) <= 1:
            return detections
        
        # Convert to format suitable for NMS
        boxes = []
        scores = []
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            boxes.append([x1, y1, x2, y2])
            scores.append(det['confidence'])
        
        boxes = np.array(boxes, dtype=np.float32)
        scores = np.array(scores, dtype=np.float32)
        
        # Apply NMS
        indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.1, iou_threshold)
        
        if len(indices) == 0:
            return detections
        
        # Return filtered detections
        filtered = []
        for i in indices.flatten():
            filtered.append(detections[i])
        
        return filtered
    
    @staticmethod
    def create_violation_summary(violations: List[Dict]) -> str:
        """
        Create a text summary of violations
        
        Args:
            violations: List of violation detections
            
        Returns:
            Summary string
        """
        if not violations:
            return "No safety violations detected ✅"
        
        violation_counts = {}
        for violation in violations:
            v_type = violation['class']
            violation_counts[v_type] = violation_counts.get(v_type, 0) + 1
        
        summary_parts = []
        total_violations = len(violations)
        
        summary_parts.append(f"⚠️ {total_violations} safety violation(s) detected:")
        
        for v_type, count in violation_counts.items():
            if count == 1:
                summary_parts.append(f"  • {v_type}")
            else:
                summary_parts.append(f"  • {v_type} ({count} instances)")
        
        return "\n".join(summary_parts)
    
    @staticmethod
    def export_detection_data(detections: List[Dict], violations: List[Dict], 
                            metadata: Dict) -> Dict:
        """
        Export detection data to structured format
        
        Args:
            detections: All detections
            violations: Violation detections
            metadata: Additional metadata
            
        Returns:
            Structured data dictionary
        """
        export_data = {
            'timestamp': datetime.now().isoformat(),
            'metadata': metadata,
            'summary': {
                'total_detections': len(detections),
                'total_violations': len(violations),
                'safety_score': PPEUtils.calculate_safety_score(violations, len(detections))
            },
            'detections': detections,
            'violations': violations,
            'violation_summary': PPEUtils.create_violation_summary(violations)
        }
        
        return export_data
    
    @staticmethod
    def save_annotated_image(image: np.ndarray, filename: str, 
                           output_dir: str = "outputs") -> str:
        """
        Save annotated image to file
        
        Args:
            image: Annotated image
            filename: Output filename
            output_dir: Output directory
            
        Returns:
            Full path to saved file
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Add timestamp to filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name, ext = os.path.splitext(filename)
        output_filename = f"{name}_{timestamp}{ext}"
        
        output_path = os.path.join(output_dir, output_filename)
        cv2.imwrite(output_path, image)
        
        return output_path
    
    @staticmethod
    def create_detection_grid(images: List[np.ndarray], titles: List[str] = None,
                            grid_size: Tuple[int, int] = None) -> np.ndarray:
        """
        Create a grid of detection images
        
        Args:
            images: List of images
            titles: Optional titles for each image
            grid_size: Grid dimensions (rows, cols)
            
        Returns:
            Grid image
        """
        if not images:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        num_images = len(images)
        
        if grid_size is None:
            # Auto-calculate grid size
            cols = int(np.ceil(np.sqrt(num_images)))
            rows = int(np.ceil(num_images / cols))
        else:
            rows, cols = grid_size
        
        # Resize all images to same size
        target_size = (300, 200)  # width, height
        resized_images = []
        
        for img in images:
            if img.shape[2] == 3:  # BGR to RGB conversion if needed
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                img_rgb = img
            
            resized = cv2.resize(img_rgb, target_size)
            resized_images.append(resized)
        
        # Fill empty slots with black images
        while len(resized_images) < rows * cols:
            resized_images.append(np.zeros((*target_size[::-1], 3), dtype=np.uint8))
        
        # Create grid
        grid_rows = []
        for row in range(rows):
            row_images = []
            for col in range(cols):
                idx = row * cols + col
                if idx < len(resized_images):
                    img = resized_images[idx]
                    
                    # Add title if provided
                    if titles and idx < len(titles):
                        img_with_title = img.copy()
                        cv2.putText(img_with_title, titles[idx], (10, 25),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        row_images.append(img_with_title)
                    else:
                        row_images.append(img)
            
            if row_images:
                grid_rows.append(np.hstack(row_images))
        
        if grid_rows:
            return np.vstack(grid_rows)
        else:
            return np.zeros((100, 100, 3), dtype=np.uint8)

class VideoProcessor:
    """Utility class for video processing operations"""
    
    @staticmethod
    def get_video_info(video_path: str) -> Dict:
        """
        Get video file information
        
        Args:
            video_path: Path to video file
            
        Returns:
            Video information dictionary
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return {}
        
        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': 0
        }
        
        info['duration'] = info['frame_count'] / info['fps'] if info['fps'] > 0 else 0
        
        cap.release()
        return info
    
    @staticmethod
    def extract_frames(video_path: str, frame_indices: List[int]) -> List[np.ndarray]:
        """
        Extract specific frames from video
        
        Args:
            video_path: Path to video file
            frame_indices: List of frame indices to extract
            
        Returns:
            List of extracted frames
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        if not cap.isOpened():
            return frames
        
        for frame_idx in sorted(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            
            if ret:
                frames.append(frame)
        
        cap.release()
        return frames
    
    @staticmethod
    def create_video_summary(violation_snapshots: List[Dict], 
                           output_path: str = "violation_summary.mp4") -> str:
        """
        Create a summary video from violation snapshots
        
        Args:
            violation_snapshots: List of violation snapshot data
            output_path: Output video path
            
        Returns:
            Path to created summary video
        """
        if not violation_snapshots:
            return ""
        
        # Video properties
        fps = 2  # Show each frame for 0.5 seconds
        frame_size = (640, 480)
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
        
        for snapshot in violation_snapshots:
            frame = snapshot['frame']
            
            # Resize frame to standard size
            frame_resized = cv2.resize(frame, frame_size)
            
            # Add timestamp overlay
            timestamp_text = f"Time: {snapshot.get('time', 'Unknown'):.2f}s"
            cv2.putText(frame_resized, timestamp_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Add violation count
            violation_count = len(snapshot.get('violations', []))
            violation_text = f"Violations: {violation_count}"
            cv2.putText(frame_resized, violation_text, (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # Write frame multiple times for duration
            for _ in range(int(fps * 0.5)):  # 0.5 second per frame
                out.write(frame_resized)
        
        out.release()
        return output_path

# Constants for easy access
SAFETY_VIOLATIONS = ['NO-Hardhat', 'NO-Mask', 'NO-Safety Vest']
SAFETY_EQUIPMENT = ['Hardhat', 'Mask', 'Safety Vest', 'helmet', 'safety-suit']
DETECTION_COLORS = {
    'safe': (0, 255, 0),      # Green
    'violation': (0, 0, 255), # Red  
    'neutral': (255, 255, 0)  # Yellow
}