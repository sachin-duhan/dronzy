from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Optional, List

@dataclass
class ModelConfig:
    model_path: str = "yolov8n.pt"  # Lightweight model for Mac
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.45
    device: str = "cpu"  # Use "mps" for M1/M2 Mac acceleration
    half_precision: bool = False

@dataclass
class StreamConfig:
    source: Optional[str] = None  # None for webcam, RTSP URL for IP camera
    frame_width: int = 640
    frame_height: int = 480
    fps: int = 30
    buffer_size: int = 1
    skip_frames: int = 2  # Process every nth frame for performance

@dataclass
class DetectionConfig:
    drone_classes: List[str] = None  # Custom drone class names if fine-tuned
    save_detections: bool = True
    output_dir: Path = Path("outputs")
    draw_boxes: bool = True
    track_objects: bool = False  # Enable tracking with ByteTrack/DeepSORT

    def __post_init__(self):
        if self.drone_classes is None:
            self.drone_classes = ["drone", "quadcopter", "UAV"]
        self.output_dir.mkdir(parents=True, exist_ok=True)