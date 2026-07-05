import os
import tempfile
from collections import defaultdict, deque

import cv2
import numpy as np
import streamlit as st

from app import (
    BOX_COLOR_PEDESTRIAN,
    BOX_COLOR_WARNING,
    BOX_COLOR_VEHICLE,
    FPS_SMOOTHING_WINDOW,
    MODEL_NAME,
    MODEL_PATH,
    MODEL_URL,
    PEDESTRIAN_CLASSES,
    SPEED_STOPPED_THRESHOLD,
    TEXT_WHITE,
    TRACK_HISTORY_LEN,
    VEHICLE_CLASSES,
    VideoStream,
    download_with_progress,
    draw_collision_banner,
    draw_label,
    draw_stats_panel,
    ensure_demo_video,
    ensure_model,
    resize_if_needed,
)
from zones import ZoneManager


st.set_page_config(page_title="Pedestrian Vehicle Safety CV", layout="wide")


def load_model():
    ensure_model()
    from ultralytics import YOLO

    return YOLO(MODEL_PATH)


def read_frame_from_upload(uploaded_file):
    suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp_file.write(uploaded_file.getbuffer())
    temp_file.flush()
    temp_file.close()
    return temp_file.name


def process_video(video_path, model, class_names, frame_limit):
    import supervision as sv

    stream = VideoStream(video_path).start()
    tracker = sv.ByteTrack()
    zones = None

    track_history = defaultdict(lambda: deque(maxlen=TRACK_HISTORY_LEN))
    fps_deque = deque(maxlen=FPS_SMOOTHING_WINDOW)
    frames = []
    stats_snapshot = {"vehicles": 0, "pedestrians": 0, "waiting": 0, "crossing": 0, "yielding": 0}

    try:
        while stream.more() and len(frames) < frame_limit:
            frame = stream.read()
            if frame is None:
                break

            frame = resize_if_needed(frame)
            h, w = frame.shape[:2]

            if zones is None:
                zones = ZoneManager(w, h)

            results = model(frame, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(results)
            detections = tracker.update_with_detections(detections)

            zones.draw_all(frame)

            stats = {"vehicles": 0, "pedestrians": 0, "waiting": 0, "crossing": 0, "yielding": 0}
            pedestrian_crossing_active = False
            unsafe_vehicle_detected = False

            for i in range(len(detections)):
                x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                class_id = int(detections.class_id[i]) if detections.class_id is not None else -1
                confidence = float(detections.confidence[i]) if detections.confidence is not None else 0.0
                track_id = int(detections.tracker_id[i]) if detections.tracker_id is not None else -1
                class_name = class_names.get(class_id, "object")

                if class_name not in VEHICLE_CLASSES and class_name not in PEDESTRIAN_CLASSES:
                    continue

                foot_point = ((x1 + x2) / 2, y2)
                track_history[track_id].append(foot_point)

                status_label = None
                box_color = TEXT_WHITE

                if class_name in PEDESTRIAN_CLASSES:
                    stats["pedestrians"] += 1
                    box_color = BOX_COLOR_PEDESTRIAN
                    if zones.is_in_crosswalk(foot_point):
                        status_label = "CROSSING"
                        stats["crossing"] += 1
                        pedestrian_crossing_active = True
                        box_color = (50, 50, 235)
                    elif zones.is_in_waiting_zone(foot_point):
                        status_label = "WAITING"
                        stats["waiting"] += 1
                        box_color = (235, 160, 50)

                elif class_name in VEHICLE_CLASSES:
                    stats["vehicles"] += 1
                    box_color = BOX_COLOR_VEHICLE

                    history = track_history[track_id]
                    if len(history) >= 2:
                        dx = history[-1][0] - history[0][0]
                        dy = history[-1][1] - history[0][1]
                        avg_speed = (dx ** 2 + dy ** 2) ** 0.5 / max(1, len(history) - 1)
                    else:
                        avg_speed = 0.0

                    is_stopped = avg_speed < SPEED_STOPPED_THRESHOLD
                    near_or_in_crosswalk = (
                        zones.is_in_stop_zone(foot_point)
                        or zones.is_in_near_crosswalk(foot_point)
                        or zones.is_in_crosswalk(foot_point)
                    )

                    if near_or_in_crosswalk and is_stopped:
                        status_label = "STOPPED"
                        box_color = (60, 200, 60)
                        if pedestrian_crossing_active:
                            stats["yielding"] += 1
                    elif near_or_in_crosswalk and not is_stopped:
                        status_label = "MOVING"
                        box_color = (0, 165, 255)
                        if pedestrian_crossing_active:
                            status_label = "NOT YIELDING"
                            box_color = BOX_COLOR_WARNING
                            unsafe_vehicle_detected = True

                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)
                id_txt = f"#{track_id} " if track_id >= 0 else ""
                label = f"{id_txt}{class_name} {confidence:.2f}"
                draw_label(frame, label, x1, y1 - 6, box_color)
                if status_label:
                    draw_label(frame, status_label, x1, y2 + 20, box_color)

            if unsafe_vehicle_detected:
                draw_collision_banner(frame, w)

            frame_time = 0.033
            fps_deque.append(1.0 / frame_time if frame_time > 0 else 0.0)
            avg_fps = sum(fps_deque) / len(fps_deque)
            draw_stats_panel(frame, stats, avg_fps)
            stats_snapshot = stats
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        stream.stop()

    return frames, stats_snapshot


st.title("Pedestrian Vehicle Safety CV")
st.caption("Browser preview of the crosswalk safety monitor built with YOLOv8, ByteTrack, and OpenCV.")

col_left, col_right = st.columns([1, 1])
with col_left:
    uploaded_file = st.file_uploader("Upload a traffic video", type=["mp4", "mov", "avi", "mkv"])
    use_demo = st.button("Use demo video")
    frame_limit = st.slider("Frames to process", min_value=1, max_value=120, value=20)

with col_right:
    st.markdown(
        """
        ### What this shows
        - Crosswalk, waiting, near-crosswalk, and stop zones
        - Vehicle and pedestrian detection boxes
        - Yielding and collision warnings
        """
    )

video_path = None
if uploaded_file is not None:
    video_path = read_frame_from_upload(uploaded_file)
elif use_demo:
    video_path = ensure_demo_video()

if video_path:
    try:
        with st.spinner("Loading model and processing video..."):
            model = load_model()
            class_names = model.names
            frames, stats = process_video(video_path, model, class_names, frame_limit)

        if frames:
            st.image(frames, caption=[f"Frame {i + 1}" for i in range(len(frames))], use_column_width=True)
            st.success(
                f"Processed {len(frames)} frame(s). Vehicles: {stats['vehicles']} | Pedestrians: {stats['pedestrians']} | Yielding: {stats['yielding']}"
            )
        else:
            st.warning("No frames were produced from the selected video.")
    except Exception as exc:
        st.error(f"Browser preview could not run the model stack: {exc}")
        fallback = np.zeros((540, 960, 3), dtype=np.uint8)
        cv2.putText(fallback, "Pedestrian Vehicle Safety CV", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(fallback, "Preview mode only", (60, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 255), 2, cv2.LINE_AA)
        cv2.putText(fallback, "Install the full ML stack to enable detection.", (60, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 1, cv2.LINE_AA)
        st.image(cv2.cvtColor(fallback, cv2.COLOR_BGR2RGB), caption="Fallback preview", use_column_width=True)
else:
    st.info("Upload a video or click 'Use demo video' to preview the project in the browser.")