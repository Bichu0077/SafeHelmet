"""
SafeHelmet PPE Detection - Minimal UI
Simple PPE Detection Application
"""

import streamlit as st
import cv2
import numpy as np
import PIL.Image as Image
import tempfile
import os
import time
from datetime import datetime
from ultralytics import YOLO

# Configure Streamlit page
st.set_page_config(
    page_title="PPE Detection",
    page_icon="🦺",
    layout="centered"
)

# Minimal CSS
st.markdown("""
<style>
    .safe { color: #28a745; font-weight: bold; }
    .unsafe { color: #dc3545; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

class PPEDetector:
    def __init__(self, model_path):
        """Initialize PPE Detector with trained model"""
        self.model_path = model_path
        self.model = None
        self.class_names = [
            'Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 
            'Person', 'Safety Cone', 'Safety Vest', 'machinery', 'vehicle', 
            'hands', 'helmet', 'person-with-helmet', 'safety-suit', 'shoes', 
            'tools', 'other'
        ]
        
        # Define safety-critical classes
        self.safety_violations = ['NO-Hardhat', 'NO-Mask', 'NO-Safety Vest']
        self.safety_equipment = ['Hardhat', 'Mask', 'Safety Vest', 'helmet', 'safety-suit']
        
        # Colors for different detection types
        self.colors = {
            'safe': (0, 255, 0),      # Green
            'violation': (0, 0, 255), # Red
            'neutral': (255, 255, 0)  # Yellow
        }
        
        self.load_model()
    
    def load_model(self):
        """Load the trained YOLO model"""
        try:
            self.model = YOLO(self.model_path)
        except Exception as e:
            st.error(f"❌ Failed to load model: {str(e)}")
            return False
        return True
    
    def get_detection_color(self, class_name):
        """Get color based on detection type"""
        if class_name in self.safety_violations:
            return self.colors['violation']
        elif class_name in self.safety_equipment:
            return self.colors['safe']
        else:
            return self.colors['neutral']
    
    def draw_detections(self, image, results):
        """Draw bounding boxes and labels on image"""
        annotated_image = image.copy()
        violations = []
        detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.class_names[class_id]
                    
                    # Store detection info
                    detection_info = {
                        'class': class_name,
                        'confidence': float(confidence),
                        'bbox': [int(x1), int(y1), int(x2), int(y2)]
                    }
                    detections.append(detection_info)
                    
                    # Check for violations
                    if class_name in self.safety_violations:
                        violations.append(detection_info)
                    
                    # Get color for this detection
                    color = self.get_detection_color(class_name)
                    
                    # Draw bounding box
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw label with confidence
                    label = f"{class_name}: {confidence:.2f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                    
                    # Draw label background
                    cv2.rectangle(annotated_image, 
                                (x1, y1 - label_size[1] - 10), 
                                (x1 + label_size[0], y1), 
                                color, -1)
                    
                    # Draw label text
                    cv2.putText(annotated_image, label, 
                              (x1, y1 - 5), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                              (255, 255, 255), 2)
        
        return annotated_image, violations, detections
    
    def detect_image(self, image, conf_threshold=0.25):
        """Perform PPE detection on a single image"""
        if self.model is None:
            return None, [], []
        
        try:
            # Run inference
            results = self.model(image, conf=conf_threshold)
            
            # Draw detections
            annotated_image, violations, detections = self.draw_detections(image, results)
            
            return annotated_image, violations, detections
        
        except Exception as e:
            st.error(f"Detection failed: {str(e)}")
            return None, [], []
    
    def is_safe(self, violations):
        """Determine if the scene is safe based on violations"""
        return len(violations) == 0

@st.cache_resource
def load_detector():
    """Load PPE detector with caching"""
    model_paths = [
        "runs/detect/SafeHelmet_PPE_yolov8s_17classes_20251105_114818/weights/best.pt",
        "model.pt",
        "best.pt"
    ]
    
    for model_path in model_paths:
        if os.path.exists(model_path):
            return PPEDetector(model_path)
    
    st.error("❌ No model found!")
    return None

def image_analysis():
    """Image Analysis with detailed results"""
    st.subheader("📸 Image Analysis")
    
    uploaded_file = st.file_uploader("Upload Image", type=['jpg', 'jpeg', 'png'])
    conf_threshold = st.slider("Confidence", 0.1, 1.0, 0.25, 0.05)
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        image_np = np.array(image)
        
        # Show original image
        st.markdown("### Original Image")
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        detector = load_detector()
        if detector:
            with st.spinner("🔍 Analyzing image for PPE violations..."):
                annotated_image, violations, detections = detector.detect_image(image_np, conf_threshold)
                
                if annotated_image is not None:
                    # Safety status
                    st.markdown("### Detection Results")
                    is_safe = len(violations) == 0
                    if is_safe:
                        st.success("✅ SAFE - No PPE violations detected")
                    else:
                        st.error(f"⚠️ UNSAFE - {len(violations)} PPE violation(s) detected")
                    
                    # Show annotated image
                    st.image(annotated_image, caption="PPE Detection Results", 
                            channels="BGR", use_column_width=True)
                    
                    # Metrics
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Detections", len(detections))
                    with col2:
                        st.metric("Violations", len(violations))
                    with col3:
                        safety_score = max(0, 100 - (len(violations) * 20))
                        st.metric("Safety Score", f"{safety_score}%")
                    
                    # Detailed detection results
                    if detections:
                        st.markdown("### Detailed Detection Results")
                        
                        # Create tabs for different types
                        tab1, tab2, tab3 = st.tabs(["All Detections", "Violations", "Safety Equipment"])
                        
                        with tab1:
                            for i, detection in enumerate(detections):
                                st.markdown(f"""
                                **Detection {i+1}:**
                                - Class: {detection['class']}
                                - Confidence: {detection['confidence']:.2f}
                                - Bounding Box: {detection['bbox']}
                                """)
                        
                        with tab2:
                            if violations:
                                for i, violation in enumerate(violations):
                                    st.error(f"""
                                    **Violation {i+1}:**
                                    - Type: {violation['class']}
                                    - Confidence: {violation['confidence']:.2f}
                                    - Location: {violation['bbox']}
                                    """)
                            else:
                                st.success("No violations detected! ✅")
                        
                        with tab3:
                            safety_equipment = [d for d in detections if d['class'] in detector.safety_equipment]
                            if safety_equipment:
                                for i, equipment in enumerate(safety_equipment):
                                    st.success(f"""
                                    **Safety Equipment {i+1}:**
                                    - Type: {equipment['class']}
                                    - Confidence: {equipment['confidence']:.2f}
                                    - Location: {equipment['bbox']}
                                    """)
                            else:
                                st.warning("No safety equipment explicitly detected.")

def video_analysis():
    """Video Analysis with detailed results"""
    st.subheader("🎥 Video Analysis")
    
    uploaded_video = st.file_uploader("Upload Video", type=['mp4', 'avi', 'mov', 'mkv'])
    
    col1, col2, col3 = st.columns(3)
    with col1:
        conf_threshold = st.slider("Confidence", 0.1, 1.0, 0.25, 0.05, key="video_conf")
    with col2:
        frame_skip = st.number_input("Frame Skip", 1, 30, 5)
    with col3:
        max_violations = st.number_input("Max Snapshots", 1, 50, 10)
    
    if uploaded_video:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_video.read())
            video_path = tmp_file.name
        
        try:
            detector = load_detector()
            if detector:
                process_video_detailed(detector, video_path, conf_threshold, frame_skip, max_violations)
        finally:
            if os.path.exists(video_path):
                os.unlink(video_path)

def process_video_detailed(detector, video_path, conf_threshold, frame_skip, max_violations):
    """Detailed video processing with full results"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        st.error("❌ Failed to open video")
        return
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    
    st.info(f"""
    **Video Information:**
    - Duration: {duration:.2f} seconds
    - FPS: {fps:.2f}
    - Total Frames: {total_frames}
    - Processing every {frame_skip} frame(s)
    """)
    
    violation_snapshots = []
    frame_number = 0
    violations_found = 0
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Create containers for live updates
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.markdown("### Live Detection Status")
        live_status = st.empty()
        live_metrics = st.empty()
    
    with col1:
        st.markdown("### Violation Snapshots")
        snapshots_container = st.empty()
    
    while cap.isOpened() and len(violation_snapshots) < max_violations:
        ret, frame = cap.read()
        if not ret:
            break
        
        progress_bar.progress(frame_number / total_frames)
        current_time = frame_number / fps
        status_text.text(f"Processing frame {frame_number}/{total_frames} - Time: {current_time:.2f}s")
        
        if frame_number % frame_skip == 0:
            annotated_frame, violations, detections = detector.detect_image(frame, conf_threshold)
            
            if violations:
                live_status.error(f"⚠️ Violations detected at {current_time:.2f}s")
                violations_found += len(violations)
                
                violation_snapshots.append({
                    'frame': annotated_frame,
                    'time': current_time,
                    'violations': violations,
                    'detections': detections,
                    'frame_number': frame_number
                })
                
                # Update snapshots display
                display_violation_snapshots_detailed(snapshots_container, violation_snapshots)
            else:
                live_status.success(f"✅ Safe at {current_time:.2f}s")
            
            live_metrics.metric("Total Violations Found", violations_found)
        
        frame_number += 1
    
    cap.release()
    
    # Final results
    st.success("✅ Video processing completed!")
    
    # Summary statistics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Violations", violations_found)
    with col2:
        st.metric("Violation Snapshots", len(violation_snapshots))
    with col3:
        violation_percentage = (len(violation_snapshots) * frame_skip / total_frames) * 100
        st.metric("Violation Rate", f"{violation_percentage:.1f}%")
    with col4:
        safety_score = max(0, 100 - violation_percentage)
        st.metric("Safety Score", f"{safety_score:.1f}%")
    
    # Generate detailed report
    if violation_snapshots:
        generate_detailed_video_report(violation_snapshots, video_path)

def display_violation_snapshots_detailed(container, snapshots):
    """Display violation snapshots with detailed information"""
    with container.container():
        if snapshots:
            recent_snapshots = snapshots[-2:]  # Show latest 2
            
            for i, snapshot in enumerate(recent_snapshots):
                st.image(snapshot['frame'], caption=f"Violation at {snapshot['time']:.2f}s",
                        use_column_width=True, channels="BGR")
                
                # Show detailed violation information
                st.markdown("**Detected Violations:**")
                for j, violation in enumerate(snapshot['violations']):
                    st.error(f"⚠️ {violation['class']} (confidence: {violation['confidence']:.2f}) at {violation['bbox']}")

def generate_detailed_video_report(violation_snapshots, video_path):
    """Generate detailed violation report with full information"""
    st.markdown("### 📋 Detailed Violation Report")
    
    # Create comprehensive report
    report_lines = [
        "SafeHelmet PPE Detection - Detailed Violation Report",
        "=" * 60,
        f"Video: {os.path.basename(video_path)}",
        f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total Violation Snapshots: {len(violation_snapshots)}",
        "",
        "Detailed Violation Analysis:",
        "-" * 40
    ]
    
    for i, snapshot in enumerate(violation_snapshots):
        report_lines.append(f"\nViolation Snapshot {i+1}:")
        report_lines.append(f"  Time: {snapshot['time']:.2f} seconds")
        report_lines.append(f"  Frame: {snapshot['frame_number']}")
        report_lines.append(f"  Total Detections: {len(snapshot.get('detections', []))}")
        report_lines.append("  Safety Violations:")
        
        for j, violation in enumerate(snapshot['violations']):
            report_lines.append(f"    {j+1}. {violation['class']}")
            report_lines.append(f"       Confidence: {violation['confidence']:.3f}")
            report_lines.append(f"       Bounding Box: {violation['bbox']}")
        
        # Add safety equipment detected in same frame
        if 'detections' in snapshot:
            safety_equipment = [d for d in snapshot['detections'] 
                              if d['class'] in ['Hardhat', 'Mask', 'Safety Vest', 'helmet', 'safety-suit']]
            if safety_equipment:
                report_lines.append("  Safety Equipment Also Detected:")
                for equipment in safety_equipment:
                    report_lines.append(f"    - {equipment['class']} (conf: {equipment['confidence']:.3f})")
    
    report_text = "\n".join(report_lines)
    
    # Offer download
    st.download_button(
        label="📥 Download Detailed Violation Report",
        data=report_text,
        file_name=f"detailed_violation_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        mime="text/plain"
    )
    
    # Display summary in expandable section
    with st.expander("📄 Report Preview"):
        st.text_area("Full Report Content", report_text, height=400)

def live_stream_analysis():
    """Live Stream Analysis with detailed violation tracking"""
    st.subheader("📹 Live Stream Analysis")
    
    # Simple controls
    col1, col2, col3 = st.columns(3)
    with col1:
        conf_threshold = st.slider("Confidence", 0.1, 1.0, 0.25, 0.05, key="live_conf")
    with col2:
        camera_index = st.number_input("Camera", 0, 5, 0)
    with col3:
        detection_interval = st.slider("Detection Interval (sec)", 0.5, 3.0, 1.0, 0.5)
    
    # Control buttons
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🎥 Start Stream", type="primary"):
            run_live_stream_detailed(camera_index, conf_threshold, detection_interval)
    with col2:
        if st.button("⏹️ Stop Stream"):
            st.session_state.stream_active = False

def run_live_stream_detailed(camera_index, conf_threshold, detection_interval):
    """Live stream with detailed violation analysis"""
    detector = load_detector()
    if not detector:
        return
    
    # Initialize camera
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        st.error(f"❌ Failed to open camera {camera_index}")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # Create containers
    frame_placeholder = st.empty()
    status_placeholder = st.empty()
    
    # Create columns for metrics and violations
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Live Metrics")
        metrics_placeholder = st.empty()
    
    with col2:
        st.markdown("### Current Frame Analysis")
        analysis_placeholder = st.empty()
    
    # Violation display
    st.markdown("### Recent Violations")
    violations_placeholder = st.empty()
    
    # Initialize session state for persistent storage
    if 'violation_snapshots' not in st.session_state:
        st.session_state.violation_snapshots = []
    if 'total_violations' not in st.session_state:
        st.session_state.total_violations = 0
    if 'stream_active' not in st.session_state:
        st.session_state.stream_active = True
    
    frame_count = 0
    last_detection = time.time()
    
    try:
        while st.session_state.stream_active and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            current_time = time.time()
            frame_count += 1
            
            # Run detection at specified intervals
            if current_time - last_detection >= detection_interval:
                annotated_frame, violations, detections = detector.detect_image(frame, conf_threshold)
                last_detection = current_time
                
                # Display annotated frame
                frame_placeholder.image(annotated_frame, channels="BGR", use_column_width=True,
                                      caption="Live PPE Detection")
                
                # Update current frame analysis
                with analysis_placeholder.container():
                    if detections:
                        st.markdown("**Current Frame Detections:**")
                        for detection in detections:
                            color = "🔴" if detection['class'] in detector.safety_violations else "🟢" if detection['class'] in detector.safety_equipment else "🟡"
                            st.write(f"{color} {detection['class']} ({detection['confidence']:.2f}) at {detection['bbox']}")
                    else:
                        st.write("No detections in current frame")
                
                # Update violations
                if violations:
                    st.session_state.total_violations += len(violations)
                    
                    # Save violation snapshot with full details
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
                    violation_data = {
                        'frame': annotated_frame.copy(),
                        'timestamp': timestamp,
                        'violations': violations,
                        'detections': detections,
                        'datetime': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    }
                    st.session_state.violation_snapshots.append(violation_data)
                    
                    # Save to file with detailed information
                    save_detailed_violation_snapshot(violation_data)
                    
                    status_placeholder.error(f"⚠️ {len(violations)} violation(s) detected!")
                else:
                    status_placeholder.success("✅ No violations detected")
                
                # Update metrics
                with metrics_placeholder.container():
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Violations", st.session_state.total_violations)
                    with col2:
                        st.metric("Snapshots Saved", len(st.session_state.violation_snapshots))
                    with col3:
                        st.metric("Frame Count", frame_count)
                
                # Display recent violations with details
                display_recent_violations_detailed(violations_placeholder)
                
            else:
                # Display original frame when not detecting
                frame_placeholder.image(frame, channels="BGR", use_column_width=True,
                                      caption="Live Stream (Detection paused)")
            
            time.sleep(0.1)
            
    except Exception as e:
        st.error(f"Stream error: {str(e)}")
    finally:
        cap.release()
        st.session_state.stream_active = False
        
        # Generate comprehensive final report
        if st.session_state.violation_snapshots:
            generate_comprehensive_live_report()

def save_detailed_violation_snapshot(violation_data):
    """Save violation snapshot with comprehensive details"""
    try:
        output_dir = "violation_snapshots"
        os.makedirs(output_dir, exist_ok=True)
        
        # Save image
        image_filename = f"violation_{violation_data['timestamp']}.jpg"
        image_path = os.path.join(output_dir, image_filename)
        cv2.imwrite(image_path, violation_data['frame'])
        
        # Save comprehensive violation details
        txt_filename = f"violation_{violation_data['timestamp']}.txt"
        txt_path = os.path.join(output_dir, txt_filename)
        
        with open(txt_path, 'w') as f:
            f.write("PPE Violation Detection Report\n")
            f.write("=" * 40 + "\n")
            f.write(f"Timestamp: {violation_data['datetime']}\n")
            f.write(f"Image File: {image_filename}\n")
            f.write(f"Total Detections: {len(violation_data.get('detections', []))}\n")
            f.write(f"Safety Violations: {len(violation_data['violations'])}\n\n")
            
            f.write("SAFETY VIOLATIONS:\n")
            f.write("-" * 20 + "\n")
            for i, violation in enumerate(violation_data['violations']):
                f.write(f"{i+1}. {violation['class']}\n")
                f.write(f"   Confidence: {violation['confidence']:.3f}\n")
                f.write(f"   Bounding Box: {violation['bbox']}\n")
                f.write("   Risk Level: High\n\n")
            
            # Add all other detections
            other_detections = [d for d in violation_data.get('detections', []) 
                              if d not in violation_data['violations']]
            if other_detections:
                f.write("OTHER DETECTIONS:\n")
                f.write("-" * 20 + "\n")
                for i, detection in enumerate(other_detections):
                    f.write(f"{i+1}. {detection['class']}\n")
                    f.write(f"   Confidence: {detection['confidence']:.3f}\n")
                    f.write(f"   Bounding Box: {detection['bbox']}\n\n")
        
    except Exception as e:
        st.error(f"Failed to save violation snapshot: {str(e)}")

def display_recent_violations_detailed(container):
    """Display recent violations with comprehensive details"""
    with container.container():
        if st.session_state.violation_snapshots:
            recent_violations = st.session_state.violation_snapshots[-3:]  # Show last 3
            
            for i, snapshot in enumerate(recent_violations):
                st.markdown(f"**Violation Snapshot {len(st.session_state.violation_snapshots) - len(recent_violations) + i + 1}**")
                st.image(snapshot['frame'], caption=f"Detected at {snapshot['datetime']}", 
                        use_column_width=True, channels="BGR")
                
                # Show detailed violation breakdown
                st.markdown("**Violation Details:**")
                for j, violation in enumerate(snapshot['violations']):
                    st.error(f"⚠️ **{violation['class']}** - Confidence: {violation['confidence']:.3f} - Location: {violation['bbox']}")
                
                # Show other detections in same frame
                other_detections = [d for d in snapshot.get('detections', []) 
                                  if d not in snapshot['violations']]
                if other_detections:
                    st.markdown("**Other detections in frame:**")
                    for detection in other_detections:
                        color = "🟢" if detection['class'] in ['Hardhat', 'Mask', 'Safety Vest', 'helmet', 'safety-suit'] else "🟡"
                        st.write(f"{color} {detection['class']} ({detection['confidence']:.2f})")
                
                st.markdown("---")
        else:
            st.info("No violations detected yet. Stream is monitoring...")

def generate_comprehensive_live_report():
    """Generate comprehensive live stream report with all details"""
    st.markdown("### 📋 Comprehensive Live Stream Report")
    
    if not st.session_state.violation_snapshots:
        st.info("No violations detected during this session.")
        return
    
    # Create detailed report
    report_lines = [
        "SafeHelmet PPE Detection - Live Stream Analysis Report",
        "=" * 60,
        f"Session Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Total Violation Snapshots: {len(st.session_state.violation_snapshots)}",
        f"Total Individual Violations: {st.session_state.total_violations}",
        "",
        "EXECUTIVE SUMMARY:",
        "-" * 20,
        f"Safety Status: {'CRITICAL' if st.session_state.total_violations > 10 else 'CONCERNING' if st.session_state.total_violations > 5 else 'ACCEPTABLE'}",
        f"Violation Rate: {len(st.session_state.violation_snapshots)} snapshots captured",
        "",
        "DETAILED VIOLATION ANALYSIS:",
        "-" * 35
    ]
    
    # Analyze violation types
    violation_types = {}
    for snapshot in st.session_state.violation_snapshots:
        for violation in snapshot['violations']:
            v_type = violation['class']
            violation_types[v_type] = violation_types.get(v_type, 0) + 1
    
    report_lines.append("\nVIOLATION TYPE BREAKDOWN:")
    for v_type, count in violation_types.items():
        report_lines.append(f"  - {v_type}: {count} instances")
    
    report_lines.append("\nTIMELINE OF VIOLATIONS:")
    report_lines.append("-" * 25)
    
    for i, snapshot in enumerate(st.session_state.violation_snapshots):
        report_lines.append(f"\nSnapshot {i+1} - {snapshot['datetime']}:")
        report_lines.append(f"  File: violation_{snapshot['timestamp']}.jpg")
        report_lines.append(f"  Violations in frame: {len(snapshot['violations'])}")
        
        for j, violation in enumerate(snapshot['violations']):
            report_lines.append(f"    {j+1}. {violation['class']} (confidence: {violation['confidence']:.3f})")
            report_lines.append(f"       Location: {violation['bbox']}")
        
        # Add safety equipment context
        safety_equipment = [d for d in snapshot.get('detections', []) 
                          if d['class'] in ['Hardhat', 'Mask', 'Safety Vest', 'helmet', 'safety-suit']]
        if safety_equipment:
            report_lines.append("  Safety equipment also detected:")
            for equipment in safety_equipment:
                report_lines.append(f"    - {equipment['class']} ({equipment['confidence']:.3f})")
    
    report_text = "\n".join(report_lines)
    
    # Display summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Session Violations", st.session_state.total_violations)
    with col2:
        st.metric("Violation Snapshots", len(st.session_state.violation_snapshots))
    with col3:
        most_common = max(violation_types, key=violation_types.get) if violation_types else "None"
        st.metric("Most Common Violation", most_common)
    with col4:
        st.metric("Files Saved", len(st.session_state.violation_snapshots) * 2)  # jpg + txt
    
    # Download comprehensive report
    st.download_button(
        "📥 Download Comprehensive Live Stream Report",
        data=report_text,
        file_name=f"comprehensive_live_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        mime="text/plain"
    )
    
    # Show file locations and summary
    st.info("💾 All violation snapshots and detailed reports saved to: ./violation_snapshots/")
    st.success(f"✅ Generated {len(st.session_state.violation_snapshots)} detailed violation reports with comprehensive analysis!")
    
    # Display violation type breakdown
    if violation_types:
        st.markdown("### 📊 Violation Type Analysis")
        for v_type, count in violation_types.items():
            st.markdown(f"- **{v_type}**: {count} instances")
    
    # Reset session state for next stream
    if st.button("🔄 Reset for New Session"):
        st.session_state.violation_snapshots = []
        st.session_state.total_violations = 0
        st.rerun()

def main():
    """Main Streamlit Application - Clean UI with detailed analysis"""
    
    st.title("🦺 PPE Detection System")
    
    # Simple model status
    detector = load_detector()
    if detector:
        st.success("✅ Model Ready")
    else:
        st.error("❌ No Model Found")
        st.info("Please ensure you have a trained model file (best.pt or model.pt)")
        return
    
    # Main tabs with full functionality
    tab1, tab2, tab3 = st.tabs(["📸 Image Analysis", "🎥 Video Analysis", "📹 Live Stream"])
    
    with tab1:
        image_analysis()
    
    with tab2:
        video_analysis()
    
    with tab3:
        live_stream_analysis()
    
    # Simple footer
    st.markdown("---")
    st.markdown("*🦺 PPE Detection System - Ensuring workplace safety*")

if __name__ == "__main__":
    main()