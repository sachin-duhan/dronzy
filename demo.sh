#!/bin/bash
# Demo script for Dronzy - Drone Detection System

echo "🚁 Dronzy Demo - Drone Detection System"
echo "========================================"
echo ""

# Check if models directory exists
if [ ! -d "models" ]; then
    echo "📦 Creating models directory..."
    mkdir -p models
fi

echo "📋 Available commands:"
echo ""
echo "1. Download models:"
echo "   make download-model      # Interactive model selection"
echo "   make download-all-models # Download all YOLO models"
echo ""
echo "2. List downloaded models:"
echo "   make list-models"
echo ""
echo "3. Test models:"
echo "   make test-model MODEL=yolov8n.pt   # Benchmark specific model"
echo "   make test-webcam MODEL=yolov8x.pt  # Test with webcam"
echo "   make compare-models                # Compare all models"
echo ""
echo "4. Run detection:"
echo "   make run                            # Run with default model"
echo "   make run MODEL=yolov8x.pt           # Run with specific model"
echo ""
echo "5. For long-range (100-300m) detection:"
echo "   Use yolov8l.pt or yolov8x.pt models"
echo "   These provide better small object detection"
echo ""

echo "💡 Quick start:"
echo "   1. make download-model  (choose model 5 for long-range)"
echo "   2. make test-webcam MODEL=yolov8x.pt"
echo "   3. make run"