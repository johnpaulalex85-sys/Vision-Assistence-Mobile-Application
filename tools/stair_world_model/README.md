# YOLO-World Stair Detection Model (`tools/stair_world_model`)

This folder exports an **independent** YOLO-Worldv2 (`yolov8s-worldv2`) ONNX model (`stairs_world.onnx` and `stairs_world_labels.txt`) for stair detection in Vision Assistant.

- Runs via **ONNX Runtime Android** inside `com.visionassistant.app.detection.StairDetector`, completely isolated from `yolov8n.tflite` and `Detector.kt`.
- If `stairs_world.onnx` or `stairs_world_labels.txt` is removed or fails to load, the rest of the application continues running normally without stair detection.

## Export to Android Assets

```bash
cd tools/stair_world_model
pip install -r requirements.txt
python export_stair_world.py --imgsz 320
```

This bakes the CLIP text embeddings for `staircase`, `stairs`, `steps`, and `flight of stairs` directly into `app/src/main/assets/stairs_world.onnx` and writes `app/src/main/assets/stairs_world_labels.txt`.
