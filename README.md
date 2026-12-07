# DriveGuard AI

DriveGuard AI is an educational computer-vision Advanced Driver Assistance System (ADAS) prototype. It combines classical OpenCV lane detection with YOLOv8n vehicle detection to process road videos and produce an annotated MP4 result.

This project is for academic demonstration only. It is not a certified safety system and must not be used for real vehicle control or collision avoidance.

## Features

- Adaptive lane detection with grayscale, Gaussian blur, Canny edges, ROI masking, Hough lines, and lane extrapolation
- Separate left/right lane status for each frame
- YOLOv8n vehicle detection for cars, motorcycles, buses, and trucks
- Heuristic Left lane / Current lane / Right lane / Unknown vehicle association
- Automotive-style frame dashboard with lane status, vehicle counts, FPS, and system state
- Headless MP4 processing
- Lane-only mode and configurable confidence threshold
- Safe output creation and missing-video/error handling

## Technology Stack

- Python 3
- OpenCV
- NumPy
- Ultralytics YOLOv8n
- Matplotlib
- Existing project virtual environment

## Project Structure

```text
road-lane-detection/
├── venv/
├── Lane.mp4
├── roadline.py
├── driveguard.py
├── yolov8n.pt
├── requirements.txt
├── output/
│   └── driveguard_output.mp4
├── docs/
│   └── driveguard_sample.jpg
└── README.md
```

`roadline.py` preserves the original lane-detection prototype. `driveguard.py` is the main application.

## Installation on Windows PowerShell

Reuse the existing virtual environment; do not create another one.

```powershell
cd "C:\Users\Administrator\DOCS\MY CODES\cv-project\road-lane-detection"
.[0mvenv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If the execution policy prevents activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.[0mvenv\Scripts\Activate.ps1
```

The project can also be run directly through the existing interpreter:

```powershell
.\venv\Scripts\python.exe driveguard.py
```

## Running DriveGuard AI

### Streamlit web dashboard

Start the interactive website:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Then open the local URL shown in the terminal, normally `http://localhost:8501`. Upload an MP4, AVI, or MOV file, choose YOLO settings, process it, preview the result, and download the annotated video.

The Streamlit app uses headless processing only; it does not open OpenCV desktop windows.

### Command-line application

Default video:

```powershell
.\venv\Scripts\python.exe driveguard.py --video Lane.mp4 --headless
```

Lane detection only:

```powershell
.\venv\Scripts\python.exe driveguard.py --video Lane.mp4 --no-yolo --headless
```

Vehicle confidence adjustment:

```powershell
.\venv\Scripts\python.exe driveguard.py --video Lane.mp4 --confidence 0.45 --headless
```

Desktop preview:

```powershell
.\venv\Scripts\python.exe driveguard.py --video Lane.mp4
```

The desktop preview can be closed by pressing `Q`.

## Command-Line Options

| Option | Purpose | Default |
|---|---|---|
| `--video` | Input MP4, AVI, or MOV path | `Lane.mp4` |
| `--no-yolo` | Disable vehicle detection | Disabled |
| `--headless` | Disable OpenCV GUI windows | Disabled |
| `--confidence` | YOLO confidence threshold | `0.35` |
| `--max-width` | Maximum processing/output width | `960` |
| `--output` | Output MP4 path | `output/driveguard_output.mp4` |

## Processing Pipeline

```mermaid
flowchart LR
    A[Video Frame] --> B[Resize Frame]
    B --> C[Lane Detection]
    C --> D[YOLOv8n]
    D --> E[Vehicle-Lane Association]
    E --> F[Dashboard Overlay]
    F --> G[Annotated MP4]
```

1. Open the input video and inspect dimensions and FPS.
2. Resize proportionally for manageable CPU processing.
3. Convert the frame to grayscale and apply Gaussian blur.
4. Use Canny edge detection and a trapezoidal region of interest.
5. Apply the probabilistic Hough line transform.
6. Separate and weight left/right candidates by slope and position.
7. Extrapolate candidates to the road boundaries.
8. Run YOLOv8n once per processed frame and filter vehicle COCO classes.
9. Draw detections and classify approximate lane association.
10. Overlay status information and write the annotated frame to MP4.

## Algorithms

### Gaussian Blur

A $5 \times 5$ Gaussian kernel reduces camera noise before edge detection.

### Canny Edge Detection

Canny finds strong spatial intensity changes using gradient thresholds.

### Region of Interest

An adaptive trapezoid retains road-region edges while suppressing irrelevant sky and roadside features.

### Probabilistic Hough Transform

`HoughLinesP` returns line segments. The application validates NumPy line shapes and safely extracts $(x_1,y_1,x_2,y_2)$ coordinates before filtering.

### YOLOv8n

YOLOv8n performs pretrained one-stage object detection. The system filters COCO classes 2 (car), 3 (motorcycle), 5 (bus), and 7 (truck). The model is loaded once, and CPU inference is used by default.

### Lane Association

The center of every vehicle box is compared with the extrapolated bottom endpoints of detected lane boundaries. This produces a heuristic label, not a calibrated distance or lane departure measurement.

## Verified Results

The following validation was executed against the existing `Lane.mp4`:

- Lane-only run: 891 frames processed
- Lane-detected frames: 792
- Full YOLO run: 891 frames processed
- Vehicle detections: 764
- Actual vehicle classes: 749 cars and 15 trucks
- Processing time with CPU YOLO: approximately 40.63 seconds
- Measured processing FPS: 21.93
- Output verified readable as `output/driveguard_output.mp4`
- Missing-video test produced a useful error message

An actual annotated frame is stored at `docs/driveguard_sample.jpg`.

## Limitations

- Lane detection may become uncertain in rain, glare, snow, shadows, or poorly marked roads.
- YOLO detections are not temporally tracked; the same vehicle may be counted in multiple frames.
- Vehicle counts represent frame detections, not unique vehicles.
- Lane association is a geometric heuristic.
- The project does not estimate real-world vehicle distance or speed.
- It does not provide certified collision avoidance or lane-departure prediction.
- Overall reliability depends on camera position and road geometry.

## Future Enhancements

- Camera calibration and homography
- Real-world distance estimation
- Vehicle tracking with ByteTrack or SORT
- Lane-departure warning
- Temporal smoothing
- Traffic-sign recognition
- Live webcam/RTSP integration
- GPU acceleration when CUDA is verified
- Streamlit upload/download interface

## Output

The annotated video is written to:

```text
output/driveguard_output.mp4
```

The application prints the absolute output path and verification status after processing.

## Team Project Guide

### 1. Problem Statement

Vehicles require rapid interpretation of road geometry and nearby road users. DriveGuard AI demonstrates how a front-facing video can be processed to estimate visible lane boundaries and identify cars, motorcycles, buses, and trucks. The application combines classical computer vision with a pretrained deep-learning object detector.

This repository does not claim to provide autonomous driving, real-time safety decisions, collision avoidance, calibrated distance measurement, or reliable lane departure warnings.

### 2. Objectives

- Read road video frame by frame.
- Detect left and right lane candidates using OpenCV.
- Detect selected vehicle classes using YOLOv8 Nano.
- Associate a detected vehicle center with an approximate lane region.
- Overlay an automotive-style information dashboard.
- Save a playable annotated MP4.
- Provide command-line and Streamlit web interfaces.
- Explain actual results without exaggerating accuracy.

### 3. System Architecture

```mermaid
flowchart TD
    A[MP4, AVI, or MOV input] --> B[OpenCV VideoCapture]
    B --> C[Frame resize and validation]
    C --> D[Classical lane pipeline]
    C --> E[YOLOv8n vehicle pipeline]
    D --> F[Lane status and boundaries]
    E --> G[Boxes, classes, confidence, counts]
    F --> H[Heuristic lane association]
    G --> H
    H --> I[Automotive dashboard overlay]
    I --> J[VideoWriter]
    J --> K[Annotated MP4 and statistics]
```

### 4. Detailed Processing Pipeline

#### Video input

`cv2.VideoCapture()` reads frames and obtains width, height, FPS, and frame count. Frames are resized proportionally to a maximum width chosen by the application. Invalid paths, unreadable files, invalid dimensions, empty videos, and writer failures return useful errors.

#### Lane detection

The current lane implementation uses this classical pipeline:

1. **Grayscale conversion** removes color information.
2. **Gaussian blur** reduces sensor noise.
3. **Canny edge detection** finds strong intensity transitions.
4. **Polygonal ROI masking** keeps only a road-shaped region.
5. **Probabilistic Hough Transform** extracts line segments.
6. **Slope and position filtering** separates candidate left and right lines.
7. **Weighted averaging** creates a left and right boundary.
8. **Line extrapolation** extends boundaries to adaptive vertical image positions.

The implementation safely validates Hough line shapes and handles `None` results. It is a classical approximation and may not follow every curve correctly.

#### Vehicle detection

Ultralytics YOLOv8 Nano is loaded once for the complete video rather than once for every frame. The classes are filtered to:

| COCO ID | Display name |
|---|---|
| 2 | Car |
| 3 | Motorcycle |
| 5 | Bus |
| 7 | Truck |

Every valid result receives a bounding box, confidence, class label, and approximate lane association.

#### Lane and vehicle association

The horizontal center of a vehicle box is compared with the bottom positions of reliable left and right lane boundaries:

- Left lane
- Current lane
- Right lane
- Unknown

This is a geometric heuristic. It is not real-world distance estimation and should not be described as lane-departure detection.

#### Output and dashboard

`cv2.VideoWriter()` writes annotated frames using the MP4V codec. The Streamlit and CLI modes use the same `process_video()` function, so processing behavior remains consistent. The dashboard reports lane status, left/right status, vehicle count, vehicle classes, processing FPS, and system state.

### 5. Repository Structure

```text
road-lane-detection/
├── app.py                         Streamlit web dashboard
├── driveguard.py                  Main CLI and shared processing pipeline
├── roadline.py                    Preserved original lane prototype
├── Lane.mp4                       Default demonstration video
├── yolov8n.pt                     YOLOv8 Nano pretrained weights
├── requirements.txt               Python dependencies
├── README.md                      Project and setup guide
├── venv/                          Existing Windows virtual environment
├── docs/
│   └── driveguard_sample.jpg      Real annotated result screenshot
├── models/
│   └── lane/                      Lane-model research/checkpoints
└── output/
    └── driveguard_output.mp4      Processed command-line video
    └── driveguard_web_output.mp4   Processed web-video result
```

Not every file shown above is required for a basic run. `app.py`, `driveguard.py`, `Lane.mp4`, `yolov8n.pt`, OpenCV, NumPy, Ultralytics, and Streamlit are the main runtime components.

### 6. Windows Setup for Teammates

Open PowerShell and clone or copy the project.

```powershell
cd "C:\Users\Administrator\DOCS\MY CODES\cv-project"
cd road-lane-detection
```

Reuse the existing environment. Do not create another environment unless the existing `venv` cannot run on your computer.

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m pip show ultralytics opencv-python streamlit
```

For a new team member using a separate computer:

```powershell
cd "PATH_TO\road-lane-detection"
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If Windows prevents activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

Test that Python and dependencies load:

```powershell
.\venv\Scripts\python.exe -c "import cv2, numpy, ultralytics; print('Environment OK')"
```

### 7. Run the Project

#### Streamlit website

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501` or use the Network URL printed in the terminal.

Workflow:

1. Upload MP4, AVI, or MOV video.
2. Enable or disable YOLO.
3. Adjust confidence and output width.
4. Select **Analyze video**.
5. Preview the result.
6. Download `driveguard_output.mp4`.

#### Command-line demo

```powershell
.\venv\Scripts\python.exe driveguard.py --video Lane.mp4 --headless
```

Lane-only mode:

```powershell
.\venv\Scripts\python.exe driveguard.py --video Lane.mp4 --no-yolo --headless
```

Custom confidence:

```powershell
.\venv\Scripts\python.exe driveguard.py --video Lane.mp4 --confidence 0.45 --headless
```

Desktop preview:

```powershell
.\venv\Scripts\python.exe driveguard.py --video Lane.mp4
```

Press `Q` to close the desktop preview.

### 8. Command-Line Options

| Option | Purpose | Default |
|---|---|---|
| `--video` | Input video path | `Lane.mp4` |
| `--no-yolo` | Disable YOLO vehicle detection | Disabled |
| `--headless` | Do not open OpenCV windows | Disabled |
| `--confidence` | YOLO confidence threshold | `0.35` |
| `--max-width` | Maximum processed frame width | `960` |
| `--output` | Output MP4 path | `output/driveguard_output.mp4` |

### 9. Output Files

The command-line application writes:

```text
output/driveguard_output.mp4
```

The Streamlit application writes:

```text
output/driveguard_web_output.mp4
```

A real extracted demonstration frame is stored in:

```text
docs/driveguard_sample.jpg
```

### 10. Verified Validation

The following values were measured on the existing `Lane.mp4` in this workspace:

- Frames processed: 891
- Lane-detected frames: 792
- Vehicle detections: 764
- Vehicle classes: 749 cars and 15 trucks
- CPU YOLO processing time: approximately 40.63 seconds
- Processing FPS: approximately 21.93
- Output video: readable and verified
- Missing-video test: useful error returned
- Streamlit startup: verified on `http://localhost:8501`

These are **implementation measurements, not an advertised ground-truth accuracy percentage**.

### 11. Testing Guide

| Test | Procedure | Expected result |
|---|---|---|
| Valid video | Run with `Lane.mp4` | MP4 generated and readable |
| Lane detection | Inspect left/right output | Visible boundary overlays |
| Vehicle detection | Full YOLO run | Boxes, names, confidence, counts |
| Missing lane | Dark/faded road frame | `UNCERTAIN` instead of crashing |
| Missing video | Use nonexistent path | Clear error message |
| Headless mode | Run `--headless` | No desktop window |
| Streamlit upload | Upload MP4/AVI/MOV | Preview, process, download |
| Lane-only mode | Run `--no-yolo` | Lane processing without YOLO |

### 12. Report and PowerPoint Material

Teammates can use this README to prepare the report/PPT.

#### Suggested PPT sections

1. Title and team members
2. Problem statement
3. Objectives and scope
4. Technology stack
5. Existing system study
6. System architecture diagram
7. Lane detection explanation
8. YOLOv8 Nano explanation
9. Lane and vehicle association
10. Streamlit interface
11. Data flow diagram
12. Dataset/input video details
13. Screenshots and processed frames
14. Actual test results
15. Limitations
16. Future enhancements
17. Conclusion and live demonstration

#### Suggested report sections

- Abstract
- Introduction
- Literature review
- Project objectives
- Requirements
- Methodology
- Module descriptions
- System architecture
- Algorithms
- Implementation
- Test cases
- Results
- Discussion
- Limitations
- Future scope
- Conclusion
- References

Use only the measured numbers in the Verified Validation section. Do not claim 80–90% accuracy unless the system has been evaluated against manually labeled ground truth.

#### Figures and screenshots

- `docs/driveguard_sample.jpg` — actual output frame
- `output/driveguard_output.mp4` — command-line demonstration
- Streamlit dashboard screenshot — browser interface
- Architecture Mermaid diagram — system design
- Processing pipeline Mermaid diagram — frame workflow

### 13. Accuracy Evaluation Method

To perform a defensible academic evaluation:

1. Extract frames covering straight roads, curves, shadows, faded markings, occlusions, and poor lighting.
2. Split by video sequence to avoid adjacent-frame leakage.
3. Manually label visible lane pixels or lane polylines.
4. Compare predictions with ground truth.
5. Calculate precision, recall, F1 score, and IoU separately by condition.
6. Report median and per-category results.
7. Label no-fine-tuning results as pretrained-model visual demonstration.

F1 score and overall lane accuracy are not the same as vehicle bounding-box accuracy or visual appearance.

### 14. Limitations

- The current lane detector is classical OpenCV Hough-based detection, not a verified pretrained curved-lane model.
- Straight lanes or curved roads can still be difficult to follow reliably.
- YOLO counts are frame detections, not unique tracked vehicles.
- Lane association is approximate and non-calibrated.
- The app does not estimate distance, speed, impact risk, or lane departure precisely.
- It is not suitable for certified autonomous driving or safety-critical decisions.
- Rain, glare, faded markings, shadows, occlusion, and camera angle can reduce reliability.

### 15. Future Enhancements

- Integrate a verified pretrained curved-lane model.
- Add temporal lane smoothing and stale-prediction reset.
- Add ByteTrack or SORT vehicle tracking.
- Estimate road-plane geometry through camera calibration.
- Add lane-departure warnings using calibrated measurements.
- Add debug frames, masks, confidence maps, and frame logs.
- Fine-tune on a legally usable Indian lane dataset only after verified annotations.
- Add live camera and RTSP support.
- Enable GPU inference when CUDA compatibility is confirmed.

### 16. Deploy the Streamlit App

Deployment means making the app available outside the current local computer. This app requires OpenCV, NumPy, PyTorch/Ultralytics, and video processing support, so a standard Streamlit-hosted service must run Linux-compatible Python dependencies.

#### Option A: Local network sharing

On the presenting laptop:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

Find the Windows IPv4 address:

```powershell
ipconfig
```

Teammates on the same Wi-Fi can open:

```text
http://YOUR_LAPTOP_IP:8501
```

Windows may ask to allow Streamlit through the firewall. This is temporary and only useful for a local demonstration.

#### Option B: Streamlit Community Cloud

1. Push the project to a GitHub repository.
2. Add a supported `requirements.txt`.
3. Make sure `app.py` is in the repository root.
4. Sign in to Streamlit Community Cloud.
5. Create a new app.
5. Select the GitHub repository and `app.py`.
6. Set the main file to `app.py`.
7. Deploy.

Cloud note: large model weights and uploaded 200 MB files may require hosting quotas or a paid plan. Also check the host's storage, timeout, and memory limits. Streamlit Community Cloud is suitable for sharing a small demo, but it does not guarantee continuous GPU support or long video processing.

#### Option C: Render or another Linux host

Use a command such as:

```text
streamlit run app.py --server.address 0.0.0.0 --server.port $PORT
```

Create a Linux-compatible requirements file and expose the service port. For the current project, allocate enough memory for YOLOv8n and video processing.

#### Option D: Azure or another VPS

Run the project on a Windows or Linux virtual machine and open port 8501, or place Nginx/Caddy with HTTPS in front of Streamlit. For a public share with a domain name, HTTPS and firewall configuration are recommended.

#### Deployment checklist

- Verify `Lane.mp4` and `yolov8n.pt` are included if the host is expected to load them.
- Do not expose temporary/private credential files.
- Set the upload limit according to presentation needs.
- Test MP4 codec compatibility on the server.
- Process short demonstration videos first.
- Explain that cloud processing may be slower on CPU.
- Keep the app as an academic demonstration, not a safety product.

### 17. Troubleshooting

#### Streamlit does not start

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

#### Ultralytics is missing

```powershell
.\venv\Scripts\python.exe -m pip install ultralytics
```

#### Input video is missing

Confirm the file exists and pass an absolute path if needed:

```powershell
.\venv\Scripts\python.exe driveguard.py --video "C:\full\path\Lane.mp4" --headless
```

#### Output video does not open

- Verify `output/driveguard_output.mp4` exists.
- Reprocess with a supported MP4 input.
- Try VLC Media Player.
- Confirm there were readable frames and that VideoWriter opened successfully.

#### No lane output is visible

The road markings may be missing, obscured, poorly lit, or outside the adaptive ROI. This is reported as uncertain rather than fabricated.

#### Slow processing

- Reduce `--max-width` to 640.
- Use lane-only mode with `--no-yolo`.
- Process a shorter clip.
- Do not expect real-time FPS on every CPU laptop.

### 18. Team Responsibilities Template

- Project lead: scope, presentation, documentation
- Lane detection: OpenCV pipeline and frame evaluation
- YOLO detection: vehicle results and confidence tuning
- Web interface: Streamlit layout and user workflow
- Testing: test cases, screenshots, and output verification
- Reporting: architecture, limitations, results, PPT, and viva preparation

### 19. Viva-Oriented Short Answers

**What is the project?** A video-based ADAS demonstration for lane perception and vehicle detection.

**What algorithms are used?** Grayscale, Gaussian blur, Canny edge detection, ROI masking, Hough lines, and YOLOv8n.

**How are lanes detected?** Hough segments are filtered by slope and position, grouped into left/right candidates, averaged, and extrapolated.

**How is YOLO used?** YOLOv8n is loaded once and filters the COCO car, motorcycle, bus, and truck classes.

**How are vehicles associated with lanes?** By comparing the horizontal vehicle-box center with the bottom lane boundaries.

**Is this a curved-lane model?** Not in the current implementation. A pretrained curved-lane model has not been verified and integrated; the current lane detector is classical Hough-based processing.

**What are the limitations?** Curves, shadows, faded markings, occlusion, weather, lack of temporal tracking, and lack of calibrated distance measurement.

**How is the project reproducible?** Through `venv`, `requirements.txt`, default `Lane.mp4`, Streamlit, CLI commands, and a documented output path.
