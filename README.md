# TRAFFICVISION AI

**Intelligent Vehicle Detection, Tracking & Traffic Analytics** powered by **YOLO11n**, **BoT-SORT**, **OpenCV**, **Streamlit**, and **Plotly**.

---

## Key Features

- **Real-Time Vehicle Detection (YOLO11n):** Detects Cars (COCO ID 2), Motorcycles (COCO ID 3), Buses (COCO ID 5), and Trucks (COCO ID 7) with configurable confidence thresholds, image sizes, and category filters.
- **Persistent Multi-Object Tracking (BoT-SORT):** Assigns and maintains unique tracking IDs across consecutive frames with optional trajectory trails.
- **Configurable Virtual Counting Line:** Supports horizontal or vertical orientation, adjustable position (10%–90%), customizable colors, and bidirectional counting (`A -> B` and `B -> A`) without duplicate counts.
- **Live Processing Visualization:** Side-by-side original and annotated video frames, live FPS, active track count, and real-time category/direction counters with Start & Stop controls.
- **Interactive Analytics Dashboard:** KPI summary cards and 4 interactive Plotly charts (category distribution, category bar chart, direction comparison, and time-series crossing trend).
- **Video & Report Exports:** Download the annotated MP4 video, timestamped crossing events CSV, and full JSON analytics report.
- **Hardware Acceleration:** Automatic CUDA GPU detection (optimized for NVIDIA RTX 3050 6GB VRAM) with safe CPU fallback.

---

## Project Architecture

```text
vehicle-tracking/
├── app.py                      # Main Streamlit application & CSS theme
├── requirements.txt            # Python dependencies
├── README.md                   # Documentation
├── .gitignore
├── models/                     # YOLO11n weights (auto-downloaded on first run)
├── core/
│   ├── detector.py             # YOLO11n detector & COCO vehicle classes
│   ├── tracker.py              # BoT-SORT tracking & trajectory history
│   ├── line_crossing.py        # Virtual line geometry & crossing logic
│   ├── vehicle_counter.py      # Unique vehicle & category counting engine
│   ├── video_processor.py      # Frame-by-frame OpenCV pipeline & rendering
│   └── analytics.py            # Analytics aggregation & time-series
├── components/
│   ├── sidebar.py              # Navigation & hardware status
│   ├── dashboard.py            # Overview landing page
│   ├── video_upload.py         # Video upload, validation & metadata preview
│   ├── processing_view.py      # Detection setup, line preview, live processing & settings
│   ├── statistics.py           # KPI cards
│   └── charts.py               # Interactive Plotly visualizations
├── utils/
│   ├── device_utils.py         # CUDA/CPU detection & resolution
│   ├── video_utils.py          # Video validation, metadata, writer & cleanup
│   └── export_utils.py         # CSV & JSON report generation
├── outputs/                    # Processed MP4 videos
├── temp/                       # Temporary uploaded videos
└── tests/                      # Automated unit tests
    ├── test_counter.py
    ├── test_line_crossing.py
    └── test_video_utils.py
```

---

## Setup & Installation

1. **Create and activate a virtual environment:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install PyTorch (CUDA 12.4 for NVIDIA GPU, or CPU) and dependencies:**

   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   pip install -r requirements.txt
   ```

3. **Run automated tests:**

   ```powershell
   pytest -v
   ```

4. **Launch the application:**

   ```powershell
   streamlit run app.py
   ```

---

## Usage Workflow

1. **Video Upload:** Drag and drop an `.mp4`, `.avi`, `.mov`, or `.mkv` traffic video and inspect its resolution, FPS, frame count, and duration.
2. **Vehicle Detection:** Adjust confidence threshold, image size, active vehicle classes, and configure the virtual counting line orientation/position with a live frame preview.
3. **Live Processing:** Click **START PROCESSING** to run YOLO11n + BoT-SORT frame by frame and watch live counts update.
4. **Traffic Analytics & Reports:** Explore interactive Plotly charts and download the annotated MP4 video, CSV crossing log, and JSON summary report.
