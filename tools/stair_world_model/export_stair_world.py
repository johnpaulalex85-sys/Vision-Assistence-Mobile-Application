"""
Export YOLO-Worldv2 (yolov8s-worldv2) with stair prompts baked in as an
independent ONNX model (`stairs_world.onnx` + `stairs_world_labels.txt`)
for the isolated Android StairDetector module.
"""

import argparse
import shutil
from pathlib import Path
import numpy as np
import onnxruntime as ort
from ultralytics import YOLOWorld

DEFAULT_PROMPTS = [
    "staircase",
    "stairs",
    "steps",
    "flight of stairs",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO-Worldv2 stair model to ONNX.")
    parser.add_argument("--weights", default="yolov8s-worldv2.pt", help="YOLO-Worldv2 checkpoint path.")
    parser.add_argument("--imgsz", type=int, default=320, help="Square ONNX input size (default: 320).")
    parser.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS, help="Text prompts to bake into YOLO-World.")
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "app" / "src" / "main" / "assets",
        help="Destination Android assets directory.",
    )
    args = parser.parse_args()

    model = YOLOWorld(args.weights)
    model.set_classes(args.prompts)

    exported = Path(model.export(format="onnx", imgsz=args.imgsz, simplify=True, dynamic=False))
    if not exported.exists():
        raise FileNotFoundError(f"Expected ONNX export missing: {exported}")

    args.assets_dir.mkdir(parents=True, exist_ok=True)
    dest_model = args.assets_dir / "stairs_world.onnx"
    dest_labels = args.assets_dir / "stairs_world_labels.txt"
    shutil.copy2(exported, dest_model)
    dest_labels.write_text("\n".join(args.prompts) + "\n", encoding="utf-8")

    # Quick ONNX Runtime verification
    sess = ort.InferenceSession(str(dest_model), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.zeros((1, 3, args.imgsz, args.imgsz), dtype=np.float32)
    out = sess.run(None, {in_name: dummy})[0]
    size_mb = dest_model.stat().st_size / (1024 * 1024)
    print(f"Exported {dest_model} ({size_mb:.2f} MB), output shape={out.shape}")
    print(f"Wrote {dest_labels} ({len(args.prompts)} prompts)")


if __name__ == "__main__":
    main()
