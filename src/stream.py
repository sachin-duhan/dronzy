import cv2
import threading
from queue import Queue
from typing import Optional, Generator
import time

class VideoStream:
    def __init__(self, stream_config):
        self.config = stream_config
        self.capture = None
        self.frame_queue = Queue(maxsize=self.config.buffer_size)
        self.stopped = False
        self.thread = None

    def start(self):
        source = 0 if self.config.source is None else self.config.source

        self.capture = cv2.VideoCapture(source)

        if isinstance(source, int):  # Webcam
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.frame_width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
            self.capture.set(cv2.CAP_PROP_FPS, self.config.fps)

        if not self.capture.isOpened():
            raise ValueError(f"Failed to open video source: {source}")

        self.stopped = False
        self.thread = threading.Thread(target=self._capture_frames)
        self.thread.daemon = True
        self.thread.start()

        print(f"Stream started from: {source}")
        return self

    def _capture_frames(self):
        frame_count = 0
        while not self.stopped:
            ret, frame = self.capture.read()

            if not ret:
                self.stopped = True
                break

            # Skip frames for performance
            frame_count += 1
            if frame_count % self.config.skip_frames != 0:
                continue

            # Clear old frames if buffer is full
            if self.frame_queue.full():
                self.frame_queue.get()

            self.frame_queue.put(frame)

    def read(self) -> Optional[cv2.Mat]:
        if self.frame_queue.empty():
            return None
        return self.frame_queue.get()

    def read_generator(self) -> Generator:
        while not self.stopped:
            frame = self.read()
            if frame is not None:
                yield frame
            else:
                time.sleep(0.01)

    def stop(self):
        self.stopped = True
        if self.thread is not None:
            self.thread.join(timeout=2)
        if self.capture is not None:
            self.capture.release()
        print("Stream stopped")

    def __del__(self):
        self.stop()