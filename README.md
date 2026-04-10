# Video Tampering & Deepfake Detection System

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch)
![License](https://img.shields.io/badge/license-MIT-green)

A production-ready, modular system designed to detect whether a video is authentic or has been manipulated (e.g., deepfakes, splicing, tampering). This repository implements both state-of-the-art Deep Learning approaches and traditional Computer Vision techniques to provide a robust, dual-layered detection mechanism.

## 🌟 Key Features

* **Modular Architecture**: Clean, decoupled codebase making it extremely easy to maintain, extend, and deploy in production environments.
* **Dual Approach Detection**:
  * **Deep Learning Pipeline**: Utilizes a PyTorch `ResNet50` feature extractor coupled with an `LSTM` for temporal sequence modeling, effectively capturing inter-frame anomalies and temporal inconsistencies common in deepfakes.
  * **Traditional Computer Vision**: Employs a Random Forest classifier utilizing Local Binary Patterns (LBP) for textures, Fast Fourier Transform (FFT) high-frequency edge energy, and frame difference averages.
* **Automated Data Pipeline**: Built-in scripts for extracting frames, formatting tensors, downloading sample data, and efficient dataset ingestion via custom PyTorch DataLoaders.
* **Evaluation & Visualization**: Comprehensive metrics calculation (ROC-AUC, Precision, Recall, F1-Score). Includes advanced interpretability tools like **Grad-CAM** and **Heatmaps** to visualize *where* the model is looking when it makes a tampering prediction.

## 📂 Project Structure

```bash
video_tampering_detection/
├── dataset/                    # Dataset loaders (PyTorch Dataset) and sample download scripts
├── preprocessing/              # Video frame extraction and raw tensor transformations
├── models/                     # Architectures (ResNetLSTM and TraditionalClassifier)
├── training/                   # PyTorch training loops, loss functions, optimizer configurations
├── evaluation/                 # Metrics calculators and explainable AI visualizers
├── utils/                      # Global configurations, reproducible seeds, and Loggers
├── main.py                     # Main CLI Entry Point
└── requirements.txt            # Python environment dependencies
```

## 🚀 Getting Started

Follow these step-by-step instructions to get the system running on your local machine or server.

### 1. Prerequisites

Ensure you have Python 3.8+ installed. A CUDA-compatible GPU is highly recommended for faster training and inference.

### 2. Installation

Clone the repository and install the required dependencies:

```bash
git clone https://github.com/yourusername/video_tampering_detection.git
cd video_tampering_detection
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Data Preparation

For a quick test, you can download a synthetic sample dataset. In a proper production setup, you should place your real datasets (e.g., FaceForensics++, Celeb-DF) inside the `dataset/data/` folder following this structure:
* `dataset/data/authentic/`
* `dataset/data/tampered/`

Download the sample dataset using the built-in CLI:

```bash
python main.py --mode download
```

## 🧠 Usage & CLI Guide

The project is heavily driven by `main.py` which acts as the CLI entry point.

### Training the Deep Learning Model

To train the ResNet+LSTM model on your dataset:

```bash
python main.py --mode train --model dl
```

**What this does:**
1. Loads the dataset from the authentic/tampered directories.
2. Performs an 80/20 train-validation split.
3. Trains the `ResNetLSTM` model for the configured number of epochs.
4. Logs progress to the console.
5. Saves the training history plot to the `output/` directory.
6. Saves the best model checkpoint weights to `checkpoints/best_dl_model.pth`.

### Running Inference (Prediction)

To predict whether a specific video is manipulated or authentic using the trained Deep Learning model:

```bash
python main.py --mode predict --model dl --video path/to/your/video.mp4
```

**Output Example:**
```text
202X-XX-XX HH:MM:SS - Main - INFO - Analyzing video: path/to/your/video.mp4 using dl model
202X-XX-XX HH:MM:SS - Main - INFO - Loaded pretrained weights.
202X-XX-XX HH:MM:SS - Main - INFO - --- RESULT ---
202X-XX-XX HH:MM:SS - Main - INFO - Prediction: Tampered
202X-XX-XX HH:MM:SS - Main - INFO - Tampered Probability Score: 0.9421
202X-XX-XX HH:MM:SS - Main - INFO - --------------
```

*(Note: You can also experiment with the traditional CV approach by changing `--model` to `traditional` during prediction.)*

## ⚙️ Configuration

All major hyperparameters and directory paths are defined in `utils/config.py`. You can adjust:
* `BATCH_SIZE`
* `EPOCHS`
* `LEARNING_RATE`
* `SEQ_LENGTH` (Number of frames processed per video)
* `IMAGE_SIZE` (Input resolution for the network)

## 🔬 Reproducibility

To ensure experimental reproducibility, the codebase uses a unified `set_seed()` function inside `main.py` which fixes seeds across `random`, `numpy`, and `torch` (including CuDNN determinism).

## 📊 Visualizations & Explainability

If you are a researcher or developer wanting to understand model decisions, you can utilize the `Visualizer` and `GradCAM` classes located in `evaluation/visualization.py`. These tools will generate attention heatmaps overlaying the original video frames, highlighting the exact artifacts or regions the model considers "tampered."

## 🤝 Contributing

Contributions are welcome! Please follow these steps:
1. Fork the repository.
2. Create your feature branch (`git checkout -b feature/AmazingFeature`).
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`).
4. Push to the branch (`git push origin feature/AmazingFeature`).
5. Open a Pull Request.

## 📝 License

Distributed under the MIT License. See `LICENSE` for more information.

Built by Haile Tassew March 2026.