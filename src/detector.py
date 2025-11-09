import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
from typing import Optional, Dict, Any, List
import torch
import json

class DroneDetector:
    def __init__(self, model_config):
        self.config = model_config
        self.model = None
        self.device = self._setup_device()
        self.model_config_data = None
        self.drone_keywords = ['drone', 'uav', 'quadcopter', 'aircraft', 'bird', 'kite', 'airplane']
        self.allowed_classes = None  # Will be set from config file

    def _setup_device(self):
        if self.config.device == "auto":
            if torch.backends.mps.is_available():
                return "mps"
            elif torch.cuda.is_available():
                return "cuda"
            else:
                return "cpu"
        return self.config.device

    def load_model(self, model_path: Optional[str] = None):
        model_path = Path(model_path or self.config.model_path)

        # Check for config file
        config_path = model_path.with_suffix('.json')
        if config_path.exists():
            with open(config_path) as f:
                self.model_config_data = json.load(f)
                print(f"📋 Loaded model config: {self.model_config_data.get('model_name', 'Unknown')}")

                # Get drone-specific classes if available
                if 'drone_classes' in self.model_config_data:
                    self.allowed_classes = self.model_config_data['drone_classes']
                    print(f"🎯 Filtering for classes: {self.allowed_classes}")

        self.model = YOLO(str(model_path))
        print(f"✅ Model loaded: {model_path.name} on {self.device}")

        # Auto-detect drone-related classes if not in config
        if self.allowed_classes is None and hasattr(self.model.model, 'names'):
            self._auto_detect_drone_classes()

    def _auto_detect_drone_classes(self):
        """Auto-detect drone-related classes from model"""
        if not hasattr(self.model.model, 'names'):
            return

        drone_classes = []
        for idx, name in self.model.model.names.items():
            if any(keyword in name.lower() for keyword in self.drone_keywords):
                drone_classes.append(idx)
                print(f"🔍 Found potential drone class: {idx} - {name}")

        if drone_classes:
            self.allowed_classes = drone_classes
        else:
            print("⚠️  No drone-specific classes found, showing all detections")

    def detect(self, frame: np.ndarray, filter_classes: bool = True) -> Dict[str, Any]:
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")

        # Run inference with class filtering if available
        if filter_classes and self.allowed_classes:
            results = self.model(
                frame,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                device=self.device,
                classes=self.allowed_classes,  # Filter to specific classes
                verbose=False
            )
        else:
            results = self.model(
                frame,
                conf=self.config.confidence_threshold,
                iou=self.config.iou_threshold,
                device=self.device,
                verbose=False
            )

        return self._process_results(results[0], filter_classes)

    def _process_results(self, result, filter_classes: bool = True):
        detections = {
            "boxes": [],
            "scores": [],
            "classes": [],
            "names": []
        }

        if result.boxes is not None:
            boxes = result.boxes
            all_boxes = boxes.xyxy.cpu().numpy()
            all_scores = boxes.conf.cpu().numpy()
            all_classes = boxes.cls.cpu().numpy().astype(int)

            # Filter detections if needed
            for i, cls in enumerate(all_classes):
                # If filtering is enabled and we have allowed classes, check if this class is allowed
                if filter_classes and self.allowed_classes and cls not in self.allowed_classes:
                    continue

                # Also filter by name if no specific classes are set
                name = result.names[cls]
                if filter_classes and self.allowed_classes is None:
                    if not any(keyword in name.lower() for keyword in self.drone_keywords):
                        continue

                detections["boxes"].append(all_boxes[i])
                detections["scores"].append(all_scores[i])
                detections["classes"].append(cls)
                detections["names"].append(name)

            # Convert lists to numpy arrays for consistency
            detections["boxes"] = np.array(detections["boxes"]) if detections["boxes"] else np.array([])
            detections["scores"] = np.array(detections["scores"]) if detections["scores"] else np.array([])
            detections["classes"] = np.array(detections["classes"]) if detections["classes"] else np.array([])

        return detections

    def draw_detections(self, frame: np.ndarray, detections: Dict) -> np.ndarray:
        annotated = frame.copy()

        for box, score, name in zip(detections["boxes"], detections["scores"], detections["names"]):
            x1, y1, x2, y2 = box.astype(int)

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label
            label = f"{name}: {score:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(annotated, (x1, y1 - label_size[1] - 5),
                         (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(annotated, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)

        return annotated