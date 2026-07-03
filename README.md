# Smart Traffic Monitoring System

## Overview

Smart Traffic Monitoring System is an AI-powered vehicle access control application developed as a Bachelor's thesis project.

The system automatically detects vehicles from entry and exit cameras, recognizes license plates using Optical Character Recognition (OCR), verifies authorization status, tracks campus visits, and provides administrators with a real-time monitoring dashboard.

The project combines computer vision, machine learning, database management, and web-based visualization into a complete intelligent traffic monitoring solution.

---

## Features

- Automatic vehicle detection from multiple camera streams
- License plate detection using YOLOv8
- OCR-based license plate recognition using EasyOCR
- License plate normalization and preprocessing
- Authorized vehicle verification
- Blacklist verification
- Fuzzy matching for OCR error tolerance
- Automatic access decision generation
- Campus visit tracking (Entry / Exit)
- Real-time dashboard built with Streamlit
- OCR image gallery
- Authorized vehicle management
- Blacklisted vehicle management
- Vehicle group management
- Detection history and statistics

---

## System Architecture

The system consists of several independent modules:

- Dual camera processing
- Vehicle detection
- OCR recognition
- Authorization engine
- Campus visit tracking
- PostgreSQL database
- Streamlit dashboard



## Technologies

| Technology | Purpose |
|------------|---------|
| Python | Core application |
| OpenCV | Video processing |
| YOLOv8 | License plate detection |
| EasyOCR | Text recognition |
| PostgreSQL | Database |
| Streamlit | Dashboard |
| pgAdmin | Database administration |

---


## Machine Learning Models

This repository does **not** include the trained model weights due to licensing and repository size limitations.

Download the required models before running the project:

- YOLOv8
- License Plate Detection Model (`best.pt`)

After downloading, place the model files inside the project root.

---


## Project Highlights

- AI-powered license plate recognition
- Multi-camera processing
- Real-time authorization
- OCR stabilization
- Partial matching algorithm
- Campus visit lifecycle tracking
- Administrative dashboard
- PostgreSQL integration

---

## Thesis Information

**Project Type**

Bachelor's Thesis

**Title**

AI-Based License Plate Recognition for Smart Traffic Monitoring

---

## License

This project was developed for academic purposes.

The repository does not include proprietary datasets, videos, or trained model weights.