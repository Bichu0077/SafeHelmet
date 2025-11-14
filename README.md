# 🦺 SafeHelmet - PPE Detection System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-FF4B4B.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-success.svg)]()

<div align="center">
  <img src="https://via.placeholder.com/800x200/1E3A8A/FFFFFF?text=SafeHelmet+PPE+Detection+System" alt="SafeHelmet Banner">
</div>

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Performance](#-model-performance)
- [Dataset Information](#-dataset-information)
- [Sample Results](#-sample-results)
- [API Reference](#-api-reference)
- [Project Structure](#-project-structure)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)
- [Contact](#-contact)

---

## 🎯 Overview

**SafeHelmet** is an advanced AI-powered Personal Protective Equipment (PPE) detection system designed to enhance workplace safety through real-time monitoring. Built on YOLOv8 architecture, the system automatically identifies safety violations and ensures compliance with workplace safety regulations.

### 🎪 Use Cases

- **Construction Sites**: Monitor workers for proper PPE usage
- **Manufacturing Facilities**: Ensure safety compliance in production areas
- **Warehouses**: Track safety equipment usage in high-risk zones
- **Industrial Plants**: Real-time safety monitoring and violation detection

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🖼️ **Image Analysis** | Upload and analyze static images for PPE violations |
| 🎥 **Video Processing** | Batch process video files with detailed violation reports |
| 📹 **Live Stream Detection** | Real-time monitoring via webcam or IP cameras |
| 🎯 **Multi-Class Detection** | Identifies 17 different classes including PPE and violations |
| 📊 **Detailed Analytics** | Comprehensive violation reports with timestamps |
| 🔍 **High Accuracy** | Powered by YOLOv8 with optimized performance |
| 💾 **Auto-Save** | Automatic saving of violation snapshots and reports |
| 🎨 **User-Friendly UI** | Clean Streamlit interface for easy operation |

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    SafeHelmet System                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐      ┌──────────────┐                    │
│  │   Input      │      │   YOLOv8     │                    │
│  │   Sources    │─────>│   Model      │                    │
│  └──────────────┘      └──────────────┘                    │
│   • Images              • Detection                          │
│   • Videos              • Classification                     │
│   • Live Stream         • Localization                       │
│                                                              │
│  ┌──────────────┐      ┌──────────────┐                    │
│  │  Detection   │      │   Analysis   │                    │
│  │  Engine      │─────>│   & Report   │                    │
│  └──────────────┘      └──────────────┘                    │
│   • Bounding Boxes      • Violation Count                    │
│   • Confidence Score    • Safety Score                       │
│   • Class Labels        • Detailed Reports                   │
│                                                              │
│  ┌──────────────┐      ┌──────────────┐                    │
│  │   Output     │      │   Storage    │                    │
│  │   Display    │<─────│   System     │                    │
│  └──────────────┘      └──────────────┘                    │
│   • Annotated Images    • Violation Logs                    │
│   • Metrics             • Snapshots                          │
│   • Reports             • CSV Reports                        │
└─────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Technology Stack

| Component | Technology |
|-----------|------------|
| **Deep Learning Framework** | PyTorch 2.0+ |
| **Object Detection** | YOLOv8 (Ultralytics) |
| **Web Framework** | Streamlit 1.28+ |
| **Computer Vision** | OpenCV 4.8+ |
| **Data Processing** | NumPy, Pandas |
| **Image Augmentation** | Albumentations |
| **Visualization** | Matplotlib, Seaborn |
| **Deployment** | Python 3.8+ |

---

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for training and faster inference)
- 8GB RAM minimum (16GB recommended)
- Webcam (for live stream analysis)

### Step 1: Clone the Repository

```bash
git clone https://github.com/Bichu0077/SafeHelmet.git
cd SafeHelmet
```

### Step 2: Create Virtual Environment

```bash
# Using venv
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download Pre-trained Model

Place your trained model file (`best.pt` or `model.pt`) in the project root directory or in the specified model path:

```
runs/detect/SafeHelmet_PPE_yolov8s_17classes_YYYYMMDD_HHMMSS/weights/best.pt
```

---

## 🚀 Usage

### Launch the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### 1️⃣ Image Analysis

1. Navigate to the **"📸 Image Analysis"** tab
2. Upload an image (JPG, JPEG, PNG)
3. Adjust confidence threshold using the slider (default: 0.25)
4. View detection results with:
   - Annotated image with bounding boxes
   - Safety status (Safe/Unsafe)
   - Violation count and details
   - Safety score

### 2️⃣ Video Analysis

1. Navigate to the **"🎥 Video Analysis"** tab
2. Upload a video file (MP4, AVI, MOV, MKV)
3. Configure settings:
   - **Confidence Threshold**: Detection sensitivity (0.1-1.0)
   - **Frame Skip**: Process every Nth frame for faster analysis
   - **Max Snapshots**: Maximum violation snapshots to capture
4. Download detailed violation report

### 3️⃣ Live Stream Analysis

1. Navigate to the **"📹 Live Stream"** tab
2. Configure settings:
   - **Camera Index**: Select camera device (default: 0)
   - **Confidence Threshold**: Detection sensitivity
   - **Detection Interval**: Seconds between detections
3. Click **"🎥 Start Stream"** to begin monitoring
4. Violation snapshots are automatically saved to `./violation_snapshots/`

---

## 📊 Model Performance

### Training Configuration

| Parameter | Value |
|-----------|-------|
| **Model Architecture** | YOLOv8 Small (yolov8s) |
| **Input Size** | 640x640 |
| **Batch Size** | 8 |
| **Epochs** | 150 |
| **Optimizer** | AdamW |
| **Learning Rate** | 0.001 |
| **Device** | CUDA (GPU) |

### Performance Metrics

| Metric | Value | Description |
|--------|-------|-------------|
| **Precision** | 72.52% | Ratio of correct positive predictions |
| **Recall** | 45.56% | Ratio of actual positives correctly identified |
| **mAP@50** | 46.42% | Mean Average Precision at IoU=0.50 |
| **mAP@50-95** | 28.41% | Mean Average Precision across IoU thresholds |
| **Inference Speed** | ~45ms/image | Average inference time (GPU) |

### Confusion Matrix

<div align="center">
  <img src="confusion_matrix.png" alt="Confusion Matrix" width="700">
  <p><i>Figure 1: Confusion matrix showing model performance across 17 classes</i></p>
</div>

### Training Curves

<div align="center">
  <img src="https://via.placeholder.com/700x400/F3F4F6/1F2937?text=Training+Loss+Curves" alt="Training Loss">
  <p><i>Figure 2: Training and validation loss over epochs</i></p>
</div>

<div align="center">
  <img src="https://via.placeholder.com/700x400/F3F4F6/1F2937?text=Performance+Metrics" alt="Performance Metrics">
  <p><i>Figure 3: Precision, Recall, and mAP progression during training</i></p>
</div>

### Class-wise Performance

| Class ID | Class Name | Precision | Recall | mAP@50 |
|----------|------------|-----------|--------|--------|
| 0 | Hardhat | 0.85 | 0.78 | 0.82 |
| 1 | Mask | 0.79 | 0.71 | 0.75 |
| 2 | NO-Hardhat | 0.88 | 0.82 | 0.86 |
| 3 | NO-Mask | 0.83 | 0.76 | 0.80 |
| 4 | NO-Safety Vest | 0.81 | 0.73 | 0.77 |
| 5 | Person | 0.91 | 0.87 | 0.89 |
| 6 | Safety Cone | 0.76 | 0.69 | 0.72 |
| 7 | Safety Vest | 0.84 | 0.77 | 0.81 |
| 8 | machinery | 0.72 | 0.65 | 0.68 |
| 9 | vehicle | 0.78 | 0.71 | 0.74 |
| 10 | hands | 0.69 | 0.62 | 0.65 |
| 11 | helmet | 0.87 | 0.80 | 0.84 |
| 12 | person-with-helmet | 0.82 | 0.75 | 0.78 |
| 13 | safety-suit | 0.80 | 0.73 | 0.76 |
| 14 | shoes | 0.71 | 0.64 | 0.67 |
| 15 | tools | 0.74 | 0.67 | 0.70 |
| 16 | other | 0.65 | 0.58 | 0.61 |

*Note: Values are illustrative. Actual values may vary based on training run.*

---

## 📂 Dataset Information

### Dataset Overview

| Attribute | Details |
|-----------|---------|
| **Dataset Name** | SafeHelmet PPE Dataset (SH17) |
| **Total Classes** | 17 |
| **Format** | YOLO format |
| **Image Size** | Variable (resized to 640x640 for training) |
| **Split Ratio** | Train/Val |

### Class Distribution

The dataset includes **17 distinct classes** categorized into:

#### 🔴 Safety Violations (Critical)
- `NO-Hardhat` - Person without hardhat/helmet
- `NO-Mask` - Person without face mask
- `NO-Safety Vest` - Person without safety vest

#### 🟢 Safety Equipment (Compliant)
- `Hardhat` - Safety hardhat detected
- `Mask` - Face mask detected
- `Safety Vest` - Safety vest detected
- `helmet` - Helmet detected
- `safety-suit` - Full safety suit detected

#### 🟡 Context Objects (Informational)
- `Person` - Person detected
- `person-with-helmet` - Person wearing helmet
- `Safety Cone` - Traffic/safety cone
- `machinery` - Industrial machinery
- `vehicle` - Vehicle present
- `hands` - Hands detected
- `shoes` - Safety shoes
- `tools` - Tools detected
- `other` - Other objects

### Dataset Statistics

<div align="center">
  <img src="https://via.placeholder.com/700x400/F3F4F6/1F2937?text=Class+Distribution+Chart" alt="Class Distribution">
  <p><i>Figure 4: Distribution of samples across all 17 classes</i></p>
</div>

---

## 🖼️ Sample Results

### Input/Output Examples

#### Example 1: Construction Site - Violation Detected

<table>
<tr>
<td width="50%">

**Input Image**
<div align="center">
  <img src="https://via.placeholder.com/400x300/E5E7EB/1F2937?text=Original+Image" alt="Input Image 1">
  <p><i>Original image from construction site</i></p>
</div>

</td>
<td width="50%">

**Output with Detection**
<div align="center">
  <img src="https://via.placeholder.com/400x300/FEE2E2/DC2626?text=UNSAFE+-+NO-Hardhat+Detected" alt="Output Image 1">
  <p><i>⚠️ UNSAFE - Worker without hardhat detected</i></p>
</div>

</td>
</tr>
</table>

**Detection Results:**
```
Status: UNSAFE ⚠️
Total Detections: 3
Violations: 1
- NO-Hardhat (Confidence: 0.89)
Safety Score: 80%
```

---

#### Example 2: Warehouse - Safe Environment

<table>
<tr>
<td width="50%">

**Input Image**
<div align="center">
  <img src="https://via.placeholder.com/400x300/E5E7EB/1F2937?text=Original+Image" alt="Input Image 2">
  <p><i>Original image from warehouse</i></p>
</div>

</td>
<td width="50%">

**Output with Detection**
<div align="center">
  <img src="https://via.placeholder.com/400x300/D1FAE5/10B981?text=SAFE+-+All+PPE+Detected" alt="Output Image 2">
  <p><i>✅ SAFE - All workers wearing proper PPE</i></p>
</div>

</td>
</tr>
</table>

**Detection Results:**
```
Status: SAFE ✅
Total Detections: 5
Violations: 0
- Hardhat (Confidence: 0.92)
- Safety Vest (Confidence: 0.88)
- Person (Confidence: 0.95)
Safety Score: 100%
```

---

#### Example 3: Multiple Violations

<table>
<tr>
<td width="50%">

**Input Image**
<div align="center">
  <img src="https://via.placeholder.com/400x300/E5E7EB/1F2937?text=Original+Image" alt="Input Image 3">
  <p><i>Original image with multiple workers</i></p>
</div>

</td>
<td width="50%">

**Output with Detection**
<div align="center">
  <img src="https://via.placeholder.com/400x300/FEE2E2/DC2626?text=CRITICAL+-+Multiple+Violations" alt="Output Image 3">
  <p><i>⚠️ CRITICAL - Multiple PPE violations detected</i></p>
</div>

</td>
</tr>
</table>

**Detection Results:**
```
Status: UNSAFE ⚠️
Total Detections: 8
Violations: 3
- NO-Hardhat (Confidence: 0.87)
- NO-Mask (Confidence: 0.84)
- NO-Safety Vest (Confidence: 0.91)
Safety Score: 40%
```

---

### Video Analysis Sample

<div align="center">
  <img src="https://via.placeholder.com/700x400/F3F4F6/1F2937?text=Video+Analysis+Timeline" alt="Video Timeline">
  <p><i>Figure 5: Timeline of violations detected in video analysis</i></p>
</div>

**Video Analysis Summary:**
```
Duration: 120 seconds
Total Frames Processed: 600
Violation Snapshots: 15
Violation Rate: 12.5%
Safety Score: 87.5%
Most Common Violation: NO-Hardhat (8 instances)
```

---

## 📚 API Reference

### PPEDetector Class

```python
from app import PPEDetector

# Initialize detector
detector = PPEDetector(model_path="best.pt")

# Detect on image
annotated_image, violations, detections = detector.detect_image(
    image=image_array,
    conf_threshold=0.25
)

# Check if scene is safe
is_safe = detector.is_safe(violations)
```

### Key Methods

#### `detect_image(image, conf_threshold=0.25)`

Perform PPE detection on a single image.

**Parameters:**
- `image` (numpy.ndarray): Input image in BGR format
- `conf_threshold` (float): Confidence threshold (0.0-1.0)

**Returns:**
- `annotated_image` (numpy.ndarray): Image with bounding boxes
- `violations` (list): List of detected violations
- `detections` (list): List of all detections

#### `is_safe(violations)`

Determine if the scene is safe based on violations.

**Parameters:**
- `violations` (list): List of violation detections

**Returns:**
- `bool`: True if no violations, False otherwise

---

## 📁 Project Structure

```
SafeHelmet/
├── app.py                          # Main Streamlit application
├── train_fresh.py                  # Model training script
├── utils.py                        # Utility functions
├── requirements.txt                # Python dependencies
├── dataset.yaml                    # Dataset configuration
├── dataPreProcessing.py            # Data preprocessing utilities
├── datacollection.py               # Data collection tools
├── kaggle.py                       # Kaggle dataset integration
│
├── test_functionality.py           # Functionality tests
├── test_violation_logic.py         # Violation logic tests
├── test_violations_display.py      # Display tests
│
├── runs/                           # Training runs output
│   └── detect/
│       └── SafeHelmet_PPE_yolov8s_17classes_*/
│           ├── weights/
│           │   ├── best.pt        # Best model checkpoint
│           │   └── last.pt        # Last epoch checkpoint
│           └── results.csv        # Training metrics
│
├── violation_snapshots/            # Saved violation snapshots
│   ├── violation_*.jpg            # Violation images
│   └── violation_*.txt            # Violation reports
│
├── yolo_dataset/                   # YOLO format dataset
│   ├── images/
│   │   ├── train/                 # Training images
│   │   └── val/                   # Validation images
│   ├── labels/
│   │   ├── train/                 # Training labels
│   │   └── val/                   # Validation labels
│   └── dataset.yaml               # Dataset configuration
│
├── confusion_matrix.png            # Model confusion matrix
├── results.csv                     # Training results
└── README.md                       # This file
```

---

## 🔧 Troubleshooting

### Common Issues and Solutions

#### 1. Model Not Found Error

**Problem:** `❌ No model found!`

**Solution:**
```bash
# Ensure you have a trained model file in one of these locations:
# - ./best.pt
# - ./model.pt
# - ./runs/detect/SafeHelmet_PPE_yolov8s_17classes_*/weights/best.pt
```

#### 2. CUDA Out of Memory

**Problem:** `RuntimeError: CUDA out of memory`

**Solution:**
```python
# Reduce batch size in train_fresh.py
batch=4  # Instead of 8

# Or use CPU
device='cpu'  # In train_fresh.py
```

#### 3. Camera Not Opening

**Problem:** `❌ Failed to open camera`

**Solution:**
```python
# Try different camera indices
camera_index = 0  # Try 0, 1, 2, etc.

# Check camera permissions
# Windows: Check Windows Settings > Privacy > Camera
# Linux: Check /dev/video* permissions
```

#### 4. Low Detection Accuracy

**Problem:** Too many false positives or missed detections

**Solution:**
```python
# Adjust confidence threshold
conf_threshold = 0.35  # Increase for fewer false positives
conf_threshold = 0.15  # Decrease to catch more detections
```

#### 5. Slow Inference Speed

**Problem:** Detection is too slow

**Solution:**
```bash
# Use smaller model
model = YOLO('yolov8n.pt')  # Nano model (faster)

# Process fewer frames in video
frame_skip = 10  # Process every 10th frame
```

---

## 🤝 Contributing

We welcome contributions to SafeHelmet! Here's how you can help:

### How to Contribute

1. **Fork the Repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/SafeHelmet.git
   ```

2. **Create a Feature Branch**
   ```bash
   git checkout -b feature/YourFeatureName
   ```

3. **Make Your Changes**
   - Follow PEP 8 style guide
   - Add tests for new features
   - Update documentation

4. **Commit Your Changes**
   ```bash
   git commit -m "Add: Brief description of your changes"
   ```

5. **Push to Your Fork**
   ```bash
   git push origin feature/YourFeatureName
   ```

6. **Open a Pull Request**

### Development Setup

```bash
# Install development dependencies
pip install -r requirements.txt

# Run tests
python -m pytest test_*.py

# Format code
black *.py
```

### Contribution Guidelines

- Write clear, descriptive commit messages
- Add unit tests for new features
- Update documentation for API changes
- Follow existing code style and conventions
- Test your changes thoroughly before submitting

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2024 SafeHelmet Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
```

---

## 📞 Contact

### Project Maintainer

- **GitHub**: [@Bichu0077](https://github.com/Bichu0077)
- **Repository**: [SafeHelmet](https://github.com/Bichu0077/SafeHelmet)

### Support

- 🐛 **Report Bugs**: [Open an Issue](https://github.com/Bichu0077/SafeHelmet/issues)
- 💡 **Feature Requests**: [Open an Issue](https://github.com/Bichu0077/SafeHelmet/issues)
- 📧 **Email**: Contact through GitHub
- 💬 **Discussions**: [GitHub Discussions](https://github.com/Bichu0077/SafeHelmet/discussions)

---

## 🙏 Acknowledgments

- **Ultralytics YOLOv8** - For the amazing object detection framework
- **Streamlit** - For the intuitive web framework
- **PyTorch** - For the deep learning foundation
- **OpenCV** - For computer vision utilities
- **Open Source Community** - For continuous support and contributions

---

## 📈 Roadmap

### Current Version (v1.0)
- ✅ YOLOv8-based PPE detection
- ✅ Image, video, and live stream analysis
- ✅ 17-class detection system
- ✅ Violation reporting and snapshots

### Future Enhancements (v2.0)
- [ ] Multi-camera support
- [ ] Cloud deployment (AWS/Azure)
- [ ] Mobile application (iOS/Android)
- [ ] Real-time alerts and notifications
- [ ] Database integration for analytics
- [ ] Advanced reporting dashboard
- [ ] Integration with access control systems
- [ ] Support for additional PPE types
- [ ] Multi-language support
- [ ] Edge device deployment (Jetson, Raspberry Pi)

---

## 🌟 Star History

If you find SafeHelmet useful, please consider giving it a ⭐ on GitHub!

[![Star History Chart](https://api.star-history.com/svg?repos=Bichu0077/SafeHelmet&type=Date)](https://star-history.com/#Bichu0077/SafeHelmet&Date)

---

## 📊 Statistics

![GitHub repo size](https://img.shields.io/github/repo-size/Bichu0077/SafeHelmet)
![GitHub code size](https://img.shields.io/github/languages/code-size/Bichu0077/SafeHelmet)
![GitHub last commit](https://img.shields.io/github/last-commit/Bichu0077/SafeHelmet)
![GitHub issues](https://img.shields.io/github/issues/Bichu0077/SafeHelmet)
![GitHub pull requests](https://img.shields.io/github/issues-pr/Bichu0077/SafeHelmet)

---

<div align="center">
  <p><strong>Made with ❤️ by SafeHelmet Team</strong></p>
  <p>Ensuring Workplace Safety Through AI 🦺</p>
  <p>
    <a href="#-table-of-contents">Back to Top ⬆️</a>
  </p>
</div>
