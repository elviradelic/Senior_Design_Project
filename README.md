# AI-Based License Plate Recognition for Smart Traffic Monitoring

## Project Overview

This project focuses on the development of an intelligent traffic monitoring system based on artificial intelligence and computer vision techniques. The system processes traffic video input, detects vehicles in real time, localizes license plates, and enables further analysis of traffic patterns within a smart campus environment.

The proposed solution is designed to support automated vehicle monitoring, data collection, and potential integration with access control systems.

---

## System Functionality

The system is designed to include the following functionalities:

* Processing video input (recorded video or live camera stream)
* Detecting vehicles using a pretrained object detection model (YOLOv8)
* Filtering relevant vehicle classes (car, bus, truck, motorcycle)
* Extracting individual vehicles from video frames
* Localizing the region of interest where the license plate is located
* Detecting license plates within the extracted vehicle region
* Recognizing license plate text using OCR techniques
* Storing detected license plates along with timestamps in a database
* Analyzing traffic patterns (e.g. vehicle frequency, peak hours)
* Supporting integration with automated access control systems (e.g. barrier gates)

---

## Technologies Used

* Python 3.11
* OpenCV for video processing and visualization
* Ultralytics YOLOv8 for object detection
* OCR library (EasyOCR or similar) for text recognition
* SQLite or relational database for data storage
* Virtual environment (venv) for dependency management

---

## System Workflow

The system follows a multi-stage processing pipeline:

1. Load video input or connect to a live camera stream
2. Process video frame by frame
3. Detect objects using a pretrained YOLOv8 model
4. Filter results to include only vehicle classes
5. Extract detected vehicles from the frame
6. Localize the region of interest containing the license plate
7. Detect the license plate within the vehicle region
8. Apply OCR to extract the license plate text
9. Store the recognized data in a database
10. Perform traffic analysis based on collected data

---


## How to Run

1. Clone the repository:

```bash id="6y4c8m"
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

2. Create a virtual environment:

```bash id="1g9q7g"
python -m venv venv
```

3. Activate the environment:

```bash id="8v4j9h"
venv\Scripts\Activate.ps1
```

4. Install dependencies:

```bash id="k6z1x8"
pip install opencv-python ultralytics easyocr
```

5. Run the project:

```bash id="2n5q0p"
python main.py
```

---

## Notes

* The current implementation includes the initial stages of the pipeline, focusing on vehicle detection and region of interest localization.
* Additional components such as OCR, database storage, and traffic analysis are part of the overall system design.
* The system can be extended to work with real-time RTSP/IP camera streams.

---

## Ethical Considerations

This system involves the processing of vehicle identification data. The design takes into account basic data privacy principles, including controlled access to data and responsible usage within defined system boundaries.

---

## Author

Elvira Delić
Final Year IT Student

---

## Project Status

The project is under active development, with the core computer vision pipeline established and further system components being integrated.

## python main.py
## streamlit run dashboard.py