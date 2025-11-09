#!/usr/bin/env python3
"""Test and benchmark different models for drone detection"""

import sys
import os
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import time
import numpy as np
import cv2
import argparse
from src.config import ModelConfig, StreamConfig, DetectionConfig
from src.detector import DroneDetector
from src.stream import VideoStream
import json

def list_models():
    """List available models"""
    models_dir = project_root / "models"
    models = []

    if models_dir.exists():
        for model_file in models_dir.glob("*.pt"):
            config_file = model_file.with_suffix('.json')
            if config_file.exists():
                with open(config_file) as f:
                    config = json.load(f)
                    models.append({
                        "file": model_file.name,
                        "name": config.get("model_name", "Unknown"),
                        "description": config.get("description", "")
                    })
            else:
                models.append({
                    "file": model_file.name,
                    "name": model_file.stem,
                    "description": "No config available"
                })

    return models

def benchmark_model(model_path: Path, frames: int = 30):
    """Benchmark a model's performance"""
    print(f"\n📊 Benchmarking: {model_path.name}")
    print("-" * 50)

    # Configure model
    model_config = ModelConfig(
        model_path=str(model_path),
        device="mps" if sys.platform == "darwin" else "auto",
        confidence_threshold=0.3  # Lower threshold for testing
    )

    # Initialize detector
    detector = DroneDetector(model_config)
    detector.load_model()

    # Create test images of different sizes
    test_sizes = [
        (640, 480, "VGA"),
        (1280, 720, "HD"),
        (1920, 1080, "Full HD")
    ]

    results = {}

    for width, height, name in test_sizes:
        # Create random test image
        test_image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)

        # Warmup
        for _ in range(3):
            detector.detect(test_image)

        # Benchmark
        times = []
        for _ in range(frames):
            start = time.time()
            detections = detector.detect(test_image)
            times.append(time.time() - start)

        avg_time = np.mean(times) * 1000  # Convert to ms
        fps = 1000 / avg_time

        results[name] = {
            "avg_time": avg_time,
            "fps": fps
        }

        print(f"  {name:8} ({width}x{height}): {avg_time:.1f}ms per frame, {fps:.1f} FPS")

    return results

def test_with_webcam(model_path: Path, duration: int = 5):
    """Test model with webcam"""
    print(f"\n📹 Testing with webcam: {model_path.name}")
    print("-" * 50)

    # Configure
    model_config = ModelConfig(
        model_path=str(model_path),
        device="mps" if sys.platform == "darwin" else "auto",
        confidence_threshold=0.4
    )

    stream_config = StreamConfig(
        source=None,  # Webcam
        skip_frames=1  # Process every frame for testing
    )

    # Initialize
    detector = DroneDetector(model_config)
    detector.load_model()

    stream = VideoStream(stream_config)

    try:
        stream.start()
        start_time = time.time()
        frame_count = 0
        detection_count = 0

        print(f"⏱️  Running for {duration} seconds...")
        print("Press 'q' to stop early\n")

        while (time.time() - start_time) < duration:
            frame = stream.read()
            if frame is None:
                continue

            frame_count += 1

            # Detect
            detections = detector.detect(frame)

            # Count detections
            if len(detections["boxes"]) > 0:
                detection_count += 1
                print(f"🎯 Frame {frame_count}: Found {len(detections['boxes'])} drone(s)")

            # Display
            annotated = detector.draw_detections(frame, detections)
            cv2.imshow(f"Model Test - {model_path.name}", annotated)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        stream.stop()
        cv2.destroyAllWindows()

    # Stats
    elapsed = time.time() - start_time
    avg_fps = frame_count / elapsed

    print(f"\n📊 Results:")
    print(f"  Frames processed: {frame_count}")
    print(f"  Detections: {detection_count}")
    print(f"  Average FPS: {avg_fps:.1f}")
    print(f"  Detection rate: {detection_count/frame_count*100:.1f}%")

def main():
    parser = argparse.ArgumentParser(description="Test drone detection models")
    parser.add_argument("--model", help="Model file name (e.g., yolov8n.pt)")
    parser.add_argument("--list", action="store_true", help="List available models")
    parser.add_argument("--benchmark", action="store_true", help="Run performance benchmark")
    parser.add_argument("--webcam", action="store_true", help="Test with webcam")
    parser.add_argument("--duration", type=int, default=10, help="Test duration in seconds")
    parser.add_argument("--all", action="store_true", help="Test all models")

    args = parser.parse_args()

    # List models
    if args.list or (not args.model and not args.all):
        models = list_models()
        if models:
            print("\n📦 Available models:")
            for i, model in enumerate(models, 1):
                print(f"  {i}. {model['file']}")
                print(f"     {model['name']}")
                print(f"     {model['description']}")
        else:
            print("❌ No models found. Run 'make download-model' first")

        if not args.list:
            print("\n💡 Usage:")
            print("  python scripts/test_model.py --model yolov8n.pt --benchmark")
            print("  python scripts/test_model.py --model yolov8n.pt --webcam")
            print("  python scripts/test_model.py --all --benchmark")
        return

    # Get model paths
    if args.all:
        models_dir = project_root / "models"
        model_paths = list(models_dir.glob("*.pt"))
        if not model_paths:
            print("❌ No models found. Run 'make download-model' first")
            return
    else:
        model_path = project_root / "models" / args.model
        if not model_path.exists():
            # Try without models/ prefix
            model_path = Path(args.model)
            if not model_path.exists():
                print(f"❌ Model not found: {args.model}")
                print("Run --list to see available models")
                return
        model_paths = [model_path]

    # Run tests
    for model_path in model_paths:
        if args.benchmark:
            benchmark_model(model_path)

        if args.webcam:
            test_with_webcam(model_path, args.duration)

        if not args.benchmark and not args.webcam:
            # Default to benchmark
            benchmark_model(model_path)

        if len(model_paths) > 1:
            print("\n" + "=" * 60)

if __name__ == "__main__":
    main()