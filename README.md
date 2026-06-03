# 🔍 AI Media Provenance & Forensic Detector

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-EE4C2C)
![Flask](https://img.shields.io/badge/Flask-3.0-lightgrey)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)
![Status](https://img.shields.io/badge/Status-Prototype-success)

A full-stack deep learning pipeline designed to detect AI-generated image manipulation and generative washing. This project shifts the forensic analysis from the easily spoofed spatial domain into the **frequency domain**, identifying underlying radioactive marking techniques and surviving structural watermark scrubbing.

---

## 📖 The Problem
As generative AI scales, identifying synthetic media relies heavily on invisible watermarking. However, malicious actors can easily bypass traditional spatial watermarks through "generative washing" (adding noise, compressing, or running the image back through a diffusion model). 

## 💡 The Solution
This application extracts the 2D Fast Fourier Transform (FFT) magnitude spectrum of an uploaded image and runs it through a custom **ResNet-50 deep learning architecture**. By analyzing the frequency domain rather than the raw pixels, the model can detect residual artifacts left by both embedded watermarks and aggressive scrubbing attempts.

---

## ⚙️ System Architecture

* **Frontend:** HTML5/CSS3 with Vanilla JavaScript for asynchronous API polling and dynamic UI rendering.
* **Backend Pipeline:** Flask REST API containerized with Gunicorn for production-grade request handling.
* **Feature Extraction:** PyTorch-based FFT transformation converting RGB tensors into isolated 1-channel magnitude spectrums.
* **Inference Engine:** ResNet-50 trained on frequency mapping. Includes an **85% Confidence Threshold** safeguard to prevent false positives on out-of-distribution media.

---

## 🔬 Methodology & Experimental Scope

To validate the hypothesis that frequency-domain analysis survives generative washing better than spatial analysis, this proof-of-concept was trained using distinct experimental parameters:
* **Target Signal Strength:** The initial dataset focuses on robust frequency signals (Amplitude 20) to clearly establish the baseline detection capabilities of the ResNet architecture. 
* **Classification Matrix:** * `Clean`: Untampered, non-watermarked original media.
  * `Marked`: Media containing frequency-based watermarks.
  * `Scrubbed`: Media that has undergone malicious attempts to remove the watermark (compression, noise injection).

---

## 🚀 Local Setup & Deployment

This application is fully containerized and cloud-ready. 

### Running Locally (Without Docker)
1. Clone the repository:
   ```bash
   git clone [https://github.com/devallapranav192k5/bluemark-detector.git](https://github.com/devallapranav192k5/bluemark-detector.git)
   cd bluemark-detector