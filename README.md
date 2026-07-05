# Pedestrian Vehicle Safety CV

A computer vision project that detects pedestrians and vehicles in a traffic video, tracks their motion over time, and highlights unsafe crosswalk behavior with on-screen safety zones and collision warnings.

The application uses YOLOv8 for object detection, ByteTrack through the `supervision` library for tracking, and OpenCV for video processing and rendering. It automatically downloads the YOLO model on first run and can also download a demo traffic clip if you do not provide a local video.

## Features

- Detects `person`, `car`, `truck`, `bus`, and `motorcycle` objects.
- Tracks objects across frames and estimates whether vehicles are moving or stopped.
- Draws configurable safety zones for the crosswalk, waiting areas, near-crosswalk area, and vehicle stop area.
- Displays a live HUD with object counts, yielding status, and FPS.
- Shows a collision warning when a vehicle is not yielding while a pedestrian is crossing.

## Project Structure

```
pedestrian-vehicle-safety-cv/
├── app.py
├── zones.py
├── requirements.txt
└── README.md
```

`app.py` contains the main application flow: model download, demo video fallback, threaded video capture, detection, tracking, zone evaluation, and rendering.

`zones.py` defines the zone geometry and helper methods used to build and draw the safety regions.

## Requirements

- Python 3.9 or newer
- A traffic or crosswalk video file, or the built-in demo clip

Install dependencies with:

```bash
pip install -r requirements.txt
```

The project depends on:

- ultralytics
- opencv-python
- supervision
- numpy
- tqdm
- requests

## Installation

```bash
git clone <your-repository-url>
cd pedestrian-vehicle-safety-cv
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the virtual environment with `venv\Scripts\activate`.

## Usage

```bash
python app.py
```

When the app starts, it checks for the YOLOv8n weights in `models/`. If the file is missing, it downloads it automatically. You will then be prompted for a traffic video path. Press Enter to use the bundled demo video fallback.

Press `Q` in the video window to exit.

## Browser Preview

To view the project in a browser, run the Streamlit entry point:

```bash
streamlit run browser_app.py
```

The browser preview lets you upload a local traffic video or open the demo video fallback. If the full ML stack is not installed, the page still loads and shows a preview panel instead of crashing.

## Configuration

The main runtime settings are defined near the top of `app.py`:

- `MODEL_NAME` controls which YOLO weights are downloaded.
- `MAX_FRAME_WIDTH` limits the render width for faster processing.
- `SPEED_STOPPED_THRESHOLD` sets the threshold used to classify a vehicle as stopped.
- `FPS_SMOOTHING_WINDOW` controls the FPS display smoothing.

## License

MIT License. See [LICENSE](LICENSE) for the full text.
