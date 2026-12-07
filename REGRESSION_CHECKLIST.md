# Regression & Stair Detection Test Checklist

Branch: `feature/stair-detection` (branched from stable `main` at `6b6e62a`)

## Baseline Recorded Before Changes
- **Existing Gradle Dependencies (`app/build.gradle.kts`)**:
  - `androidx.core:core-ktx:1.13.1`, `androidx.appcompat:appcompat:1.7.0`
  - `androidx.camera:camera-{core,camera2,lifecycle,view}:1.3.4`
  - `org.tensorflow:tensorflow-lite:2.16.1`
  - `com.google.mlkit:text-recognition:16.0.1`, `face-detection:16.1.6`, `barcode-scanning:17.3.0`
- **Added Isolated Dependency**:
  - `com.microsoft.onnxruntime:onnxruntime-android:1.27.0` (used only by `detection/StairDetector.kt`; all TFLite models unchanged)
  - `junit:junit:4.13.2` (`testImplementation` only)
- **Existing Model Assets (`app/src/main/assets/`)**:
  - `yolov8n.tflite` (12,771,680 B) — preserved
  - `labels.txt` (621 B) — preserved
  - `mobilefacenet.tflite` (5,233,552 B) — preserved
  - `stairs_labels.txt` (22 B) — preserved
- **Added Isolated Stair Model Assets**:
  - `stairs_world.onnx` (49,970,561 B, YOLOv8s-worldv2 320x320 ONNX)
  - `stairs_world_labels.txt` (44 B: `staircase`, `stairs`, `steps`, `flight of stairs`)
- **Baseline Build**: `./gradlew.bat assembleDebug --no-daemon` — `BUILD SUCCESSFUL`

---

## Automated Unit & Regression Checks (`testDebugUnitTest`)
- [x] Voice command parsing (`CommandParser`) for all existing intents (describe, OCR, faces, alerts, speech rate, torch, practice, continuous listening, intro, stairs/kerb/hole, barcode, colour, label, currency, help)
- [x] Hazard evaluation & cooldowns (`HazardEngine`) for COCO objects, smooth walls, `stairs_up`/`stairs_down`, and new `stairs` label
- [x] COCO false-bench suppression when overlapping stairs (`suppressCocoFalseBenchForStairs`)
- [x] Scene descriptions & stair query phrasing (`SceneDescriber`)
- [x] YOLO-World ONNX output parsing, letterbox unpadding, direction mapping, NMS (`StairOutputParser`)
- [x] Temporal 2-of-3 confirmation and 1-frame close-stair fast-track (`StairTemporalTracker`)

---

## On-Device Manual Regression Checklist (Physical Android Phone)
*(No physical Android device/emulator was connected during build verification; run these checks on the target phone.)*

### Existing Features (Zero Regression)
- [ ] **YOLOv8n object detection**: Detects everyday COCO objects with green boxes and spoken obstacle alerts.
- [ ] **Face detection & recognition**: ML Kit detects faces; `"Who is this"` and `"Remember face"` work with `mobilefacenet.tflite`.
- [ ] **Offline OCR**: Double-tap / `"Read text"` reads printed text offline with edge framing guidance.
- [ ] **Medicine label reader**: `"Read label"` extracts expiry, manufacturing date, batch, and MRP.
- [ ] **Barcode & QR scanner**: `"Scan barcode"` reads URLs, UPI payment info, product barcodes, and QR text.
- [ ] **Colour identification**: `"What colour"` identifies colours in normal and low light (with auto-torch).
- [ ] **Scene description**: Single-tap / `"Describe"` reads objects + wall summary.
- [ ] **Wall detection**: Smooth wall ahead triggers amber/red border + `"Wall ahead"` banner + spoken alert.
- [ ] **Existing HazardDetector (`hazards.tflite` if present)**: Runs independently with its speed gate and tracker.
- [ ] **Voice commands & TTS**: Long-press listening, continuous listening, speech speed controls, and single TTS instance work without overlap.
- [ ] **Gestures & TalkBack**: All single/multi-finger gestures, Practice Mode, and TalkBack custom actions work.
- [ ] **Hardware controls & sensors**: Volume up/down, wired/Bluetooth headset media button, shake emergency check, and tilt guidance work.
- [ ] **Haptics & spatial audio**: Left/ahead/right stereo tones and distinct vibration patterns fire correctly.
- [ ] **Foreground service & screen-off**: `VisionService` notification (`Pause alerts` / `Stop`) and background detection work with screen locked.
- [ ] **Overlays & UI**: `OverlayView`, `IntroOverlayView`, and helper `Buttons` panel render properly.

### New YOLO-World Stair Detection Module
- [ ] **Stair alerts**: Point camera at indoor/outdoor staircases; confirms `"stairs"` alert and stepped audio/vibration cue.
- [ ] **Voice query**: Say *"Are there stairs?"* or *"Any steps?"*; responds accurately using `StairDetectionManager` even when `hazards.tflite` is absent.
- [ ] **Duplicate prevention**: Overlapping stairs from `HazardDetector` (if installed) and `StairDetectionManager` do not double-announce.
- [ ] **Graceful fallback**: Remove/rename `stairs_world.onnx` or call `setStairDetectionEnabled(false)` — verify all other features continue running with zero crashes.
- [ ] **Performance comparison (Main vs `feature/stair-detection`)**:
  - [ ] Primary camera FPS & frame latency (check status bar FPS)
  - [ ] Peak RAM usage (Android Studio Profiler)
  - [ ] CPU utilization & battery drain over 10 minutes
  - [ ] Cold startup time to `"Vision Assistant ready"`
  - [ ] Logcat check for `StairDetector` inference failures or memory leaks
