
import cv2
import time
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

# Project folders
BASE_DIR = Path(__file__).resolve().parent
VIDEO_DIR = BASE_DIR / "videos"
OUTPUT_DIR = BASE_DIR / "output"

VIDEO_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# COCO class IDs:
# 2 = car, 3 = motorcycle, 5 = bus, 7 = truck
VEHICLE_CLASSES = [2, 3, 5, 7]

# Vehicle class names
VEHICLE_NAMES = {
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}


def main():
    print("\n=== AI Traffic Monitoring System ===")
    print("1. Live Webcam")
    print("2. Recorded Video")

    choice = input("Choose mode (1/2): ").strip()

    if choice == "1":
        source = 0
    elif choice == "2":
        filename = input(
            "Enter video filename from videos folder: "
        ).strip()

        video_path = VIDEO_DIR / filename

        if not video_path.is_file():
            print(f"Video not found: {video_path}")
            return

        source = str(video_path)
    else:
        print("Invalid choice!")
        return
# Load pretrained YOLO11 nano model
    model = YOLO("yolo11n.pt")

    # Open webcam or video
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Camera/video open nahi hua!")
        return

    fps_video = cap.get(cv2.CAP_PROP_FPS)
    if fps_video <= 0 or fps_video > 120:
        fps_video = 20.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / f"traffic_{timestamp}.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(output_path), fourcc, fps_video, (width, height)
    )

    if not writer.isOpened():
        print("Output video writer open nahi hua!")
        cap.release()
        return

    # Store unique tracking IDs seen during this session
    seen_ids = set()
    previous_time = time.time()

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            # Detect and track vehicles
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=VEHICLE_CLASSES,
                conf=0.25,
                verbose=False
            )

            result = results[0]
            current_count = 0

            if result.boxes is not None:
                boxes = result.boxes
                xyxy = boxes.xyxy.cpu().numpy()
                classes = boxes.cls.cpu().numpy().astype(int)
                confidences = boxes.conf.cpu().numpy()

                if boxes.id is not None:
                    track_ids = (
                        boxes.id.cpu().numpy().astype(int)
                    )
                else:
                    track_ids = [-1] * len(xyxy)

                for box, cls_id, conf, track_id in zip(
                    xyxy, classes, confidences, track_ids
                ):
                    x1, y1, x2, y2 = map(int, box)
                    name = VEHICLE_NAMES.get(cls_id, "Vehicle")
                    current_count += 1

                    if track_id >= 0:
                        seen_ids.add(int(track_id))
                        label = f"{name} ID:{track_id} {conf:.0%}"
                    else:
                        label = f"{name} {conf:.0%}"

                    cv2.rectangle(
                        frame, (x1, y1), (x2, y2),
                        (0, 255, 0), 2
                    )

                    cv2.putText(
                        frame, label, (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0), 2
                    )

            # Approximate density based on current frame
            if current_count <= 5:
                density = "LOW"
            elif current_count <= 15:
                density = "MEDIUM"
            else:
                density = "HIGH"

            now = time.time()
            elapsed = now - previous_time
            fps = 1.0 / elapsed if elapsed > 0 else 0
            previous_time = now

            cv2.rectangle(frame, (10, 10), (360, 125),
                          (0, 0, 0), -1)

            cv2.putText(
                frame, f"Vehicles Now: {current_count}",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 2
            )
            cv2.putText(
                frame, f"Unique Track IDs: {len(seen_ids)}",
                (20, 65), cv2.FONT_HERSHEY_SIMPLEX,
                0.60, (255, 255, 255), 2
            )
            cv2.putText(
                frame, f"Traffic: {density}",
                (20, 95), cv2.FONT_HERSHEY_SIMPLEX,
                0.60, (0, 255, 255), 2
            )
            cv2.putText(
                frame, f"FPS: {fps:.1f}",
                (20, 118), cv2.FONT_HERSHEY_SIMPLEX,
                0.50, (255, 255, 255), 1
            )

            writer.write(frame)
            cv2.imshow("AI Traffic Monitoring System", frame)

            # Press Q to stop
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"\nProcessed video saved at:\n{output_path}")
    print(f"Unique tracking IDs observed: {len(seen_ids)}")


if __name__ == "__main__":
    main()