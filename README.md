# AI-Based Hairnet and Face Mask Compliance Monitoring

### Local CPU-Based Vision AI | OpenCV | Ollama | Python

An AI-powered workplace hygiene monitoring system designed to monitor Personal Protective Equipment (PPE) compliance in food production and industrial environments.

This project uses OpenCV and a locally running Ollama Vision Language Model to analyze workers and identify whether they are wearing the required hairnet and face mask.

The system records compliance violations, saves timestamped evidence images, maintains violation logs, and triggers an audio alert when non-compliance is detected.

## Project Overview

Workplace hygiene is essential in food processing and manufacturing industries. Missing protective equipment can increase contamination risks and compromise safety standards.

This project provides an AI-assisted monitoring solution that checks workers' hairnet and face mask compliance using webcam or CCTV footage.

AI analysis is triggered manually by pressing the SPACE key, allowing controlled image capture and analysis.

## Key Features

- Multiple worker monitoring support.
- Hairnet compliance analysis.
- Face mask compliance analysis.
- Local Vision AI inference.
- CPU-based AI processing.
- OpenCV camera integration.
- Automatic violation evidence storage.
- Timestamped violation records.
- Audio alarm for detected violations.
- Manual AI analysis using SPACE key.
- No YOLO.
- No model training.
- No cloud AI API dependency.

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core application |
| OpenCV | Camera access and image processing |
| Ollama | Local AI model execution |
| Qwen2.5-VL 3B | Vision-language analysis |
| Requests | Local API communication |
| NumPy | Image processing |

## System Workflow

1. Start the Python application.
2. Initialize the webcam.
3. Display the live camera feed.
4. Press SPACE to capture an image.
5. Send the captured image to the local Ollama Vision AI model.
6. Analyze workers' hairnet and face mask compliance.
7. Display the AI analysis results.
8. Trigger an audio alarm when a violation is detected.
9. Save timestamped evidence images and violation logs.

## Keyboard Controls

| Key | Function |
|---|---|
| SPACE | Capture image and perform AI analysis |
| T | Test audio alarm |
| Q | Exit application |

## Project Directory Structure

```text
AI-Hairnet-Face-Mask-Compliance-Monitoring/
│
├── webcam2.py
├── ppe_new.py
├── alarm.wav
├── README.md
│
├── dataset/
│   ├── captured/
│   ├── hairnet/
│   ├── no_hairnet/
│   ├── mask/
│   └── no_mask/
│
└── violations/
    └── violation_log.txt
```

*Note: The directory structure may vary depending on the final application configuration.*

## Installation and Setup

### 1. Clone Repository

```bash
git clone https://github.com/im-taimoor/AI-Hairnet-Face-Mask-Compliance-Monitoring.git
```

```bash
cd AI-Hairnet-Face-Mask-Compliance-Monitoring
```

### 2. Install Python Dependencies

```bash
pip install opencv-python requests numpy
```

### 3. Install Ollama

Download Ollama:

https://ollama.com/

### 4. Download Vision AI Model

```bash
ollama pull qwen2.5vl:3b
```

### 5. Run Ollama

Make sure the local Ollama service is running.

### 6. Run the Application

```bash
python webcam2.py
```

## Hardware Requirements

- Windows 10 / Windows 11
- Python 3.10 or newer
- Webcam or compatible CCTV input
- Intel Core i5 or equivalent CPU
- 8 GB RAM recommended
- Ollama installed locally

## Privacy and Offline Processing

The application uses a locally installed Ollama model for AI inference.

After installing Ollama and downloading the required model, image analysis can run without sending captured worker images to a cloud AI service.

## Project Limitations

- AI inference speed depends on CPU performance and available RAM.
- Detection accuracy can vary with lighting, camera angle, and image quality.
- Analysis is manually triggered using the SPACE key.
- This is an AI-assisted prototype and requires further testing before industrial deployment.

## Future Enhancements

- Faster AI inference and reduced processing latency.
- Improved multi-worker analysis.
- CCTV integration.
- Advanced monitoring dashboard.
- Detailed compliance reports.
- Improved detection reliability.

## Author

**Taimoor Alvi**

AI & Robotics Enthusiast

GitHub: https://github.com/im-taimoor

## License

This project is intended for educational, research, and portfolio demonstration purposes.

---

**Built with Python, OpenCV, and Local Vision AI.**
