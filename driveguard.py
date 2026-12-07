import argparse
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np

try:
    from ultralytics import YOLO
    yolo_available = True
except ImportError:
    YOLO = None
    yolo_available = False


VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def preprocess_frame(frame):
    """Convert a frame to grayscale and reduce noise."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 0)


def detect_edges(frame):
    """Preprocess and return Canny edges."""
    return cv2.Canny(preprocess_frame(frame), 50, 150)


def region_of_interest(edges):
    """Mask an adaptive trapezoid around the road in the lower frame."""
    height, width = edges.shape[:2]
    polygon = np.array([
        [
            (int(width * 0.04), height),
            (int(width * 0.41), int(height * 0.58)),
            (int(width * 0.59), int(height * 0.58)),
            (int(width * 0.96), height)
        ]
    ], dtype=np.int32)
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edges, mask)


def detect_hough_lines(cropped_edges):
    """Run the probabilistic Hough transform and safely return a list of lines."""
    lines = cv2.HoughLinesP(
        cropped_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=40,
        minLineLength=35,
        maxLineGap=100,
    )
    if lines is None:
        return []

    flattened = []
    try:
        array = np.asarray(lines)
        if array.ndim == 3:
            array = array.reshape(-1, 4)
        elif array.ndim == 2:
            array = array.reshape(-1, 4)
        else:
            return []

        for point in array:
            if len(point) >= 4:
                x1, y1, x2, y2 = map(int, point[:4])
                flattened.append((x1, y1, x2, y2))
    except (TypeError, ValueError) as exc:
        print(f"Warning: could not parse Hough lines: {exc}")

    return flattened


def average_lane_lines(lines, height, width):
    """Filter lane candidates by slope and position, then fit weighted averages."""
    left = []
    right = []

    for x1, y1, x2, y2 in lines:
        if x2 == x1:
            continue

        slope = (y2 - y1) / float(x2 - x1)
        if abs(slope) < 0.35:
            continue

        length = float(np.hypot(x2 - x1, y2 - y1))
        midpoint_x = (x1 + x2) / 2.0

        if slope < 0 and midpoint_x < width * 0.58:
            left.append((slope, x1, y1, x2, y2, length))
        elif slope > 0 and midpoint_x > width * 0.42:
            right.append((slope, x1, y1, x2, y2, length))

    return left, right


def fit_lane_boundary(candidates, height, y_top, y_bottom):
    """Fit one lane boundary and extrapolate it to the lower and upper ROI limits."""
    if not candidates:
        return None

    slopes = np.array([item[0] for item in candidates], dtype=np.float64)
    xs = np.array([(item[1] + item[3]) / 2.0 for item in candidates], dtype=np.float64)
    ys = np.array([(item[2] + item[4]) / 2.0 for item in candidates], dtype=np.float64)
    weights = np.array([item[5] for item in candidates], dtype=np.float64)

    slope = float(np.average(slopes, weights=weights))
    x_mean = float(np.average(xs, weights=weights))
    y_mean = float(np.average(ys, weights=weights))

    if abs(slope) < 0.35:
        return None

    intercept = y_mean - slope * x_mean
    x_bottom = int(round((y_bottom - intercept) / slope))
    x_top = int(round((y_top - intercept) / slope))

    if not np.isfinite([x_bottom, x_top]).all():
        return None

    return ((x_top, int(y_top)), (x_bottom, int(y_bottom)), slope, intercept)


def detect_lanes(frame, lane_thickness=3):
    """Detect and draw left/right lane boundaries."""
    height, width = frame.shape[:2]
    if height < 20 or width < 20:
        return frame.copy(), {"detected": 0, "left": False, "right": False,
                              "left_boundary": None, "right_boundary": None}

    edges = detect_edges(frame)
    cropped = region_of_interest(edges)
    lines = detect_hough_lines(cropped)
    left_candidates, right_candidates = average_lane_lines(lines, height, width)

    y_top = int(height * 0.58)
    y_bottom = height
    left_boundary = fit_lane_boundary(left_candidates, height, y_top, y_bottom)
    right_boundary = fit_lane_boundary(right_candidates, height, y_top, y_bottom)

    overlay = frame.copy()
    left_found = left_boundary is not None
    right_found = right_boundary is not None

    if left_found:
        cv2.line(overlay, left_boundary[0], left_boundary[1], (0, 255, 0), lane_thickness)
    if right_found:
        cv2.line(overlay, right_boundary[0], right_boundary[1], (0, 255, 0), lane_thickness)

    detected = int(left_found and right_found)
    return overlay, {
        "detected": detected,
        "left": left_found,
        "right": right_found,
        "left_boundary": left_boundary,
        "right_boundary": right_boundary,
    }


def classify_vehicle_lane(center_x, lane_status, width):
    """Heuristically associate a vehicle center with left/current/right road regions."""
    left = lane_status.get("left_boundary")
    right = lane_status.get("right_boundary")

    if not lane_status.get("left") or not lane_status.get("right"):
        return "Unknown"

    left_x = left[1][0]
    right_x = right[1][0]

    if left_x <= right_x:
        if center_x < left_x:
            return "Left lane"
        if center_x > right_x:
            return "Right lane"
        return "Current lane"

    if center_x < width * 0.5:
        return "Left lane"
    return "Right lane"


def draw_dashboard(frame, lane_status, vehicle_count, class_counts, fps,
                   yolo_enabled, lane_only=False):
    """Draw an automotive-inspired information dashboard."""
    height, width = frame.shape[:2]
    panel_width = min(390, max(280, width // 3))

    cv2.rectangle(frame, (10, 10), (10 + panel_width, 188), (18, 28, 42), -1)
    cv2.rectangle(frame, (10, 10), (10 + panel_width, 188), (70, 190, 235), 2)

    cv2.putText(frame, "DRIVEGUARD AI", (24, 43), cv2.FONT_HERSHEY_SIMPLEX,
                0.78, (80, 220, 255), 2)
    cv2.putText(frame, "ADAS ROAD PERCEPTION", (24, 68), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (220, 220, 220), 1)

    if lane_status["detected"]:
        lane_text, lane_color = "LANES: DETECTED", (80, 230, 140)
    elif lane_status["left"] or lane_status["right"]:
        lane_text, lane_color = "LANES: UNCERTAIN", (0, 200, 255)
    else:
        lane_text, lane_color = "LANES: NOT DETECTED", (60, 80, 255)

    cv2.putText(frame, lane_text, (24, 98), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, lane_color, 2)

    left_text = "LEFT: OK" if lane_status["left"] else "LEFT: UNCERTAIN"
    right_text = "RIGHT: OK" if lane_status["right"] else "RIGHT: UNCERTAIN"
    cv2.putText(frame, left_text, (24, 122), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (80, 230, 140) if lane_status["left"] else (0, 200, 255), 1)
    cv2.putText(frame, right_text, (190, 122), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (80, 230, 140) if lane_status["right"] else (0, 200, 255), 1)

    cv2.putText(frame, f"Vehicles: {vehicle_count}", (24, 148), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (255, 255, 255), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (190, 148), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (255, 255, 255), 2)

    labels = ", ".join(f"{name}:{count}" for name, count in sorted(class_counts.items()))
    if not labels:
        labels = "No vehicle detections"
    if lane_only:
        status = "SYSTEM: LANE-ONLY"
    elif yolo_enabled:
        status = "SYSTEM: YOLO ACTIVE"
    else:
        status = "SYSTEM: YOLO UNAVAILABLE"

    cv2.putText(frame, labels[:48], (24, 174), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (200, 220, 240), 1)
    cv2.putText(frame, status, (width - 240, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (80, 220, 255), 1)

    return frame


def initialize_yolo(use_yolo, model_path="yolov8n.pt", confidence=0.35):
    if not use_yolo:
        print("YOLO disabled: lane-only mode enabled.")
        return None
    if not yolo_available:
        print("Warning: Ultralytics is not installed. Lane-only mode is running.")
        return None

    if not os.path.exists(model_path):
        print(f"Warning: YOLO weights not found: {model_path}")
        print("Lane-only mode is running; place yolov8n.pt in the project directory.")
        return None

    try:
        print("Loading YOLOv8n model...")
        model = YOLO(model_path)
        print("YOLOv8n loaded successfully on CPU by default.")
        return model
    except Exception as exc:
        print(f"Warning: YOLO model could not be loaded: {exc}")
        print("Continuing in lane-only mode.")
        return None


def process_video(video_path="Lane.mp4", use_yolo=True, headless=False,
                  confidence=0.35, max_width=960,
                  output_path="output/driveguard_output.mp4", lane_thickness=3):
    """Process a video and return a summary dictionary."""
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Input video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open input video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video frame dimensions.")
    if fps <= 0:
        fps = 25.0

    scale = min(1.0, max_width / float(width))
    out_width = max(2, int(width * scale))
    out_height = max(2, int(height * scale))

    output_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_width, out_height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("VideoWriter could not open. Check codec and output path.")

    model = initialize_yolo(use_yolo, confidence=confidence)
    frame_count = 0
    total_vehicle_detections = 0
    lane_detected_frames = 0
    class_totals = Counter()
    start_time = time.time()
    processing_fps = 0.0

    print(f"DriveGuard AI started: {video_path}")
    print(f"Frames: {total_frames if total_frames > 0 else 'unknown'}, "
          f"FPS: {fps:.2f}, Size: {out_width}x{out_height}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (out_width, out_height), interpolation=cv2.INTER_AREA)
            result, lane_status = detect_lanes(frame, lane_thickness=lane_thickness)
            lane_detected_frames += lane_status["detected"]

            vehicle_count = 0
            frame_class_counts = Counter()

            if model is not None:
                try:
                    predictions = model(
                        frame,
                        imgsz=640,
                        conf=confidence,
                        classes=list(VEHICLE_CLASSES.keys()),
                        verbose=False,
                        device="cpu",
                    )

                    for prediction in predictions:
                        if prediction.boxes is None:
                            continue
                        for box in prediction.boxes:
                            xyxy = box.xyxy[0].detach().cpu().numpy()
                            x1, y1, x2, y2 = map(int, xyxy.tolist())
                            confidence_value = float(box.conf[0].detach().cpu().item())
                            class_id = int(box.cls[0].detach().cpu().item())
                            name = VEHICLE_CLASSES.get(class_id, model.names.get(class_id, str(class_id)))

                            center_x = (x1 + x2) // 2
                            center_y = (y1 + y2) // 2
                            association = classify_vehicle_lane(center_x, lane_status, out_width)

                            cv2.rectangle(result, (x1, y1), (x2, y2), (235, 150, 45), 2)
                            cv2.putText(result, f"{name} {confidence_value:.2f}",
                                        (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                                        0.48, (235, 150, 45), 2)
                            cv2.putText(result, association,
                                        (x1, min(out_height - 8, y2 + 15)), cv2.FONT_HERSHEY_SIMPLEX,
                                        0.38, (220, 220, 220), 1)

                            vehicle_count += 1
                            frame_class_counts[name] += 1
                            class_totals[name] += 1
                except Exception as exc:
                    print(f"Warning: YOLO inference failed on frame {frame_count + 1}: {exc}")

            frame_count += 1
            total_vehicle_detections += vehicle_count

            elapsed = max(time.time() - start_time, 1e-6)
            processing_fps = frame_count / elapsed
            result = draw_dashboard(
                result,
                lane_status,
                vehicle_count,
                frame_class_counts,
                processing_fps,
                model is not None,
                lane_only=(model is None and not use_yolo),
            )

            writer.write(result)

            if not headless:
                cv2.imshow("DriveGuard AI - ADAS", result)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Processing stopped by user.")
                    break

            if frame_count % 25 == 0:
                percent = (frame_count / total_frames * 100) if total_frames > 0 else 0
                print(f"Processed {frame_count} frames" +
                      (f" ({percent:.1f}%)" if percent else ""))
    finally:
        cap.release()
        writer.release()
        if not headless:
            cv2.destroyAllWindows()

    elapsed = max(time.time() - start_time, 1e-6)
    if frame_count == 0:
        print("Warning: the video contained no readable frames.")

    summary = {
        "processed_frames": frame_count,
        "total_vehicle_detections": total_vehicle_detections,
        "lane_detected_frames": lane_detected_frames,
        "processing_time_seconds": round(elapsed, 2),
        "processing_fps": round(frame_count / elapsed, 2),
        "vehicle_class_counts": dict(class_totals),
        "output_path": output_path,
    }

    print("\n--- DRIVEGUARD RESULTS ---")
    print(f"Processed frames: {frame_count}")
    print(f"Lane-detected frames: {lane_detected_frames}")
    print(f"Total vehicle detections: {total_vehicle_detections}")
    print(f"Vehicle classes: {dict(class_totals) if class_totals else 'none'}")
    print(f"Processing time: {elapsed:.2f} seconds")
    print(f"Processing FPS: {summary['processing_fps']:.2f}")
    print(f"Output: {output_path}")

    if frame_count > 0:
        output_cap = cv2.VideoCapture(output_path)
        print("Output verification:", "readable" if output_cap.isOpened() else "FAILED")
        output_cap.release()

    return summary


def main(video_path, use_yolo=True, headless=True, confidence=0.35,
         max_width=960, output_path="output/driveguard_output.mp4"):
    try:
        return process_video(video_path, use_yolo, headless, confidence,
                             max_width, output_path)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DriveGuard AI - ADAS road perception")
    parser.add_argument("--video", default="Lane.mp4", help="Input MP4, AVI, or MOV video")
    parser.add_argument("--no-yolo", action="store_true", help="Run lane detection only")
    parser.add_argument("--headless", action="store_true", help="Process without GUI windows")
    parser.add_argument("--confidence", type=float, default=0.35,
                        help="YOLO confidence threshold (default: 0.35)")
    parser.add_argument("--max-width", type=int, default=960,
                        help="Maximum output frame width")
    parser.add_argument("--output", default="output/driveguard_output.mp4",
                        help="Annotated MP4 output path")
    args = parser.parse_args()

    if not 0.05 <= args.confidence <= 0.95:
        parser.error("--confidence must be between 0.05 and 0.95")

    main(args.video, not args.no_yolo, args.headless,
         args.confidence, args.max_width, args.output)
