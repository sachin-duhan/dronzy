#!/usr/bin/env python3
import cv2
import argparse
import sys
from pathlib import Path

from src.config import ModelConfig, StreamConfig, DetectionConfig
from src.detector import DroneDetector
from src.stream import VideoStream


def parse_args():
    parser = argparse.ArgumentParser(description="Dronzy - Drone Detection System")

    # Model arguments
    parser.add_argument("--model", default="yolov8n.pt", help="Model path or name")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IOU threshold")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps", "auto"],
                       help="Device to run inference")

    # Stream arguments
    parser.add_argument("--source", default=None, help="Video source (webcam: None, RTSP: url)")
    parser.add_argument("--skip-frames", type=int, default=2, help="Process every nth frame")

    # Output arguments
    parser.add_argument("--no-display", action="store_true", help="Don't show video output")
    parser.add_argument("--save", action="store_true", help="Save output video")
    parser.add_argument("--output-dir", default="outputs", help="Output directory")

    return parser.parse_args()


def main():
    args = parse_args()

    # Handle model path - check if it's in models/ directory
    model_path = args.model
    if not Path(model_path).exists():
        # Try models/ directory
        models_path = Path("models") / model_path
        if models_path.exists():
            model_path = str(models_path)
        else:
            print(f"❌ Model not found: {args.model}")
            print("Available options:")
            print("  1. Download a model: make download-model")
            print("  2. List models: make list-models")
            sys.exit(1)

    # Initialize configurations
    model_config = ModelConfig(
        model_path=model_path,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device
    )

    stream_config = StreamConfig(
        source=args.source,
        skip_frames=args.skip_frames
    )

    detection_config = DetectionConfig(
        save_detections=args.save,
        output_dir=Path(args.output_dir)
    )

    # Initialize detector and stream
    detector = DroneDetector(model_config)
    detector.load_model()

    stream = VideoStream(stream_config)

    # Video writer for saving output
    video_writer = None
    if args.save:
        output_path = detection_config.output_dir / "drone_detection.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            stream_config.fps // stream_config.skip_frames,
            (stream_config.frame_width, stream_config.frame_height)
        )

    try:
        stream.start()
        print("Press 'q' to quit")

        for frame in stream.read_generator():
            # Detect drones
            detections = detector.detect(frame)

            # Draw detections
            annotated_frame = detector.draw_detections(frame, detections)

            # Display results
            if not args.no_display:
                cv2.imshow("Dronzy - Drone Detection", annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # Save video
            if video_writer:
                video_writer.write(annotated_frame)

            # Print detection info
            if detections["boxes"].size > 0:
                print(f"Detected {len(detections['boxes'])} drone(s)")

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        stream.stop()
        if video_writer:
            video_writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
