#!/usr/bin/env python3
"""Download various drone detection models for testing"""

from ultralytics import YOLO
import torch
import os
from pathlib import Path
import json
import subprocess
import sys

# Model configurations for drone detection
MODELS = {
    "1": {
        "name": "YOLOv8n - Nano (Fastest)",
        "model": "yolov8n.pt",
        "size": "6.3MB",
        "fps_estimate": "45 FPS",
        "range": "50-100m",
        "description": "Fastest, good for real-time on laptop"
    },
    "2": {
        "name": "YOLOv8s - Small",
        "model": "yolov8s.pt",
        "size": "22MB",
        "fps_estimate": "30 FPS",
        "range": "75-150m",
        "description": "Balanced speed and accuracy"
    },
    "3": {
        "name": "YOLOv8m - Medium",
        "model": "yolov8m.pt",
        "size": "52MB",
        "fps_estimate": "20 FPS",
        "range": "100-200m",
        "description": "Good accuracy, moderate speed"
    },
    "4": {
        "name": "YOLOv8l - Large",
        "model": "yolov8l.pt",
        "size": "87MB",
        "fps_estimate": "15 FPS",
        "range": "150-250m",
        "description": "High accuracy, slower"
    },
    "5": {
        "name": "YOLOv8x - Extra Large (Best for range)",
        "model": "yolov8x.pt",
        "size": "136MB",
        "fps_estimate": "10 FPS",
        "range": "200-300m",
        "description": "Best for long-range detection"
    },
    "6": {
        "name": "YOLOv9c - Compact",
        "model": "yolov9c.pt",
        "size": "51MB",
        "fps_estimate": "25 FPS",
        "range": "100-200m",
        "description": "Latest architecture, good balance"
    },
    "7": {
        "name": "YOLOv9e - Enhanced (Best accuracy)",
        "model": "yolov9e.pt",
        "size": "189MB",
        "fps_estimate": "8 FPS",
        "range": "250-350m",
        "description": "Best for multi-rotor classification"
    }
}

# Drone-specific Roboflow models
ROBOFLOW_MODELS = {
    "8": {
        "name": "Drone Detection - Roboflow",
        "url": "https://universe.roboflow.com/workspace/drone-detection-qtfqe/model/1",
        "description": "Pre-trained on various drone types"
    },
    "9": {
        "name": "Multi-rotor UAV - Roboflow",
        "url": "https://universe.roboflow.com/aideveloper/multirotor-drone-detection",
        "description": "Specialized for multi-rotor drones"
    }
}

# Map COCO class names to IDs (common objects we want to filter)
DRONE_RELATED_CLASSES = [
    "airplane", "bird", "kite"  # These might be confused with drones
]

def get_device():
    """Detect best available device"""
    if torch.backends.mps.is_available():
        return "mps", "MPS (Metal Performance Shaders)"
    elif torch.cuda.is_available():
        return "cuda", "CUDA GPU"
    else:
        return "cpu", "CPU"

def download_ultralytics_model(model_key):
    """Download Ultralytics YOLO model"""
    model_info = MODELS[model_key]
    print(f"\n📥 Downloading {model_info['name']}...")
    print(f"   Size: {model_info['size']}")
    print(f"   Expected FPS: {model_info['fps_estimate']}")
    print(f"   Effective Range: {model_info['range']}")

    model_path = Path("models") / model_info["model"]

    # Download model
    model = YOLO(model_info["model"])

    # Save to models directory
    model_path.parent.mkdir(exist_ok=True)

    # Save model config
    config = {
        "model_name": model_info["name"],
        "model_file": model_info["model"],
        "description": model_info["description"],
        "drone_classes": [],  # Will be updated after analysis
        "filter_classes": True,
        "class_names": model.model.names if hasattr(model.model, 'names') else {}
    }

    # Analyze classes for drone-related objects
    if hasattr(model.model, 'names'):
        print(f"\n📊 Model has {len(model.model.names)} classes")

        # Find potentially drone-related classes
        drone_candidates = []
        for idx, name in model.model.names.items():
            if any(keyword in name.lower() for keyword in ['drone', 'uav', 'quadcopter', 'aircraft', 'bird', 'kite']):
                drone_candidates.append((idx, name))

        if drone_candidates:
            print("🔍 Potentially drone-related classes found:")
            for idx, name in drone_candidates:
                print(f"   Class {idx}: {name}")
            config["drone_classes"] = [idx for idx, _ in drone_candidates]

    # Save config
    config_path = model_path.with_suffix('.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)

    print(f"\n✅ Model downloaded successfully")
    print(f"   Saved to: models/{model_info['model']}")
    print(f"   Config: {config_path}")

    return model_path, config

def download_roboflow_model(model_key):
    """Instructions for Roboflow models"""
    model_info = ROBOFLOW_MODELS[model_key]
    print(f"\n📥 {model_info['name']}")
    print(f"   {model_info['description']}")
    print(f"\n🔗 To download this model:")
    print(f"   1. Visit: {model_info['url']}")
    print(f"   2. Click 'Download' and select 'YOLOv8'")
    print(f"   3. Extract to 'models/roboflow/' directory")
    print(f"\n   Or use Roboflow CLI:")
    print(f"   pip install roboflow")
    print(f"   # Then follow instructions on the model page")

def list_downloaded_models():
    """List all downloaded models"""
    models_dir = Path("models")
    if not models_dir.exists():
        return []

    models = []
    for model_file in models_dir.glob("*.pt"):
        config_file = model_file.with_suffix('.json')
        if config_file.exists():
            with open(config_file) as f:
                config = json.load(f)
                models.append((model_file.name, config.get("model_name", "Unknown")))
        else:
            models.append((model_file.name, "No config"))

    return models

def main():
    print("=" * 60)
    print("🚁 Dronzy Model Downloader")
    print("=" * 60)

    # Check device
    device, device_name = get_device()
    print(f"\n🖥️  Device: {device_name}")

    # List downloaded models
    downloaded = list_downloaded_models()
    if downloaded:
        print("\n📦 Already downloaded models:")
        for model_file, model_name in downloaded:
            print(f"   • {model_file}: {model_name}")

    # Show model options
    print("\n🎯 Available Models for Drone Detection:")
    print("\n--- Ultralytics YOLO Models ---")
    for key, model in MODELS.items():
        print(f"  [{key}] {model['name']}")
        print(f"      {model['description']}")
        print(f"      Size: {model['size']} | FPS: {model['fps_estimate']} | Range: {model['range']}")

    print("\n--- Specialized Drone Models ---")
    for key, model in ROBOFLOW_MODELS.items():
        print(f"  [{key}] {model['name']}")
        print(f"      {model['description']}")

    print("\n  [0] Download ALL Ultralytics models")
    print("  [q] Quit")

    # Get user choice
    choice = input("\n📝 Enter your choice: ").strip().lower()

    if choice == 'q':
        print("Exiting...")
        sys.exit(0)
    elif choice == '0':
        print("\n🚀 Downloading all Ultralytics models...")
        for key in MODELS.keys():
            download_ultralytics_model(key)
    elif choice in MODELS:
        download_ultralytics_model(choice)
    elif choice in ROBOFLOW_MODELS:
        download_roboflow_model(choice)
    else:
        print("❌ Invalid choice")
        sys.exit(1)

    print("\n✨ Done! Use 'make test-model MODEL=<model_file>' to test")

if __name__ == "__main__":
    main()