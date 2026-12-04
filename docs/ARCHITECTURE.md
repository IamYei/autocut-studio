# AutoCut Studio Architecture

## 1. High-Level Topology

AutoCut Studio pairs a **native cross-platform Avalonia UI (.NET / C#) desktop application** with the **Python AI & Media Sidecar (`autocut/`)**:

```text
+-----------------------------------------------------------------------+
|                    AutoCut.Desktop (Avalonia 11 / C#)                 |
|  Four-Stage Shell:  Source  ->  Cut  ->  Output Setup  ->  Output     |
|  - Dual Edition (External / Internal via Build & Runtime Flags)       |
|  - Live Multi-Language i18n (zh-CN / en-US / ko-KR / ja-JP)           |
|  - Custom Skia Controls: Timeline, Waveform, Filmstrip, Render Bar    |
+-----------------------------------+-----------------------------------+
                                    |
        +---------------------------+---------------------------+
        v                                                       v
+-------------------------------+       +-------------------------------+
|        AutoCut.Media          |       |         AutoCut.Core          |
| - LibMpvPlayer (Cross-platform|       | - Event / Multi-Source Model  |
|   HW Decode: VideoToolbox /   |       | - Segment & Chapter Timeline  |
|   D3D11VA / VA-API / NVDEC)   |       | - Undo/Redo Command Stack     |
| - SidecarClient (JSON/JSONL   |       | - Rich Metadata & Roles       |
|   Process & Cancellation)     |       | - Setlist CSV Reconciler      |
| - Persistent Export Queue     |       | - Naming Template Engine      |
| - Fallback Frame Previewer    |       | - Project (.autocutproj) I/O  |
+---------------+---------------+       +-------------------------------+
                |
                v  (UTF-8 JSON stdout / JSONL progress stream / argv array)
+-----------------------------------------------------------------------+
|                    Python AI & Media Sidecar (autocut/)               |
| - Media Index & Exact Frame Engine (media.py, mpeg2.py, hevc.py)      |
| - Universal Multi-Modal Show Detector (universal.py)                  |
|   * Program Archetype Presets: Weekly Music / Gayo Festival /         |
|     Award Show / Concert-Festival / Generic + Inkigayo & Music Bank   |
| - Fast ONNX Visual Scene Classifier (scene_model.py + stage-card)     |
| - Audio Classifier (Apple SoundAnalysis / Portable YAMNet ONNX)       |
| - OCR Engine (Apple Vision / Portable PP-OCRv4 ONNX)                  |
| - Audio Performance Reference Matcher (performance.py)                |
| - Optional Local Face Library (faces.py / face_library.py)            |
| - Metadata, Chapters & Sidecar Exporters (metadata_export.py)         |
| - Studio Thumbnail Contact Sheet / Collage Generator (collage.py)     |
+-----------------------------------------------------------------------+
```

## 2. Generalizing Beyond Single Shows

Rather than locking detection to hardcoded episode layouts, AutoCut uses a three-tier recognition strategy:

1. **Program-Agnostic Multi-Modal Core (`autocut/universal.py`)**:
   - **Audio Structure**: Fast audio classification (YAMNet ONNX / SoundAnalysis / RMS fallback) segments sustained music, speech/MC, applause/cheering, and quiet transitions.
   - **Fast Visual Pass**: Sub-sampled proxy frames scored by lightweight batched ONNX visual models (`scene-classifier.onnx` / `stage-card.onnx`) + frame-diff scene cuts + lower-third overlay change detection.
   - **Selective OCR**: Runs only on frames where title/award graphics appear or change, caching results by image & engine hash.
   - **Boundary Refinement**: Refines candidate start/end to exact zero-based source display frames `[start_frame, end_frame)`.
2. **Program Archetype Presets**:
   - `auto`, `weekly-music`, `gayo-festival`, `award-show`, `concert-festival`, `generic`, plus specialized profiles `inkigayo` and `music-bank`.
   - Presets control active segment kinds (`stage`, `mc`, `interview`, `award`, `encore`, `vcr`, `chart`, `ad`, `red_carpet`, `other`), chapter types (`song`, `intro`, `interlude`, `nomination`, `reveal`, `speech`), default filters, and naming defaults.
3. **Human-in-the-Loop & Cross-Recording Priors**:
   - Setlist CSV reconciliation highlights missing performances, duplicates, and extra stages.
   - Audio performance references align reviewed stages & chapters across alternate feeds/edits.
   - Local face library (YuNet + SFace) provides reviewable identity suggestions.

## 3. Hardware Decoding Strategy

- **Playback**: `LibMpvPlayer` dynamically loads `libmpv` and enables platform-native hardware decoding (`hwdec=auto-safe`: VideoToolbox on macOS, D3D11VA/NVDEC on Windows, VA-API/NVDEC on Linux), real-time deinterlacing for `1080i`, and HDR-to-SDR tone mapping.
- **Cut-Point Verification**: On pause or frame-stepping, the desktop app pairs playback with exact source-frame PNG preview from the backend (`preview` command) so cut boundaries are verified against the exact frame index `[start_frame, end_frame)`.
- **Export & Collage**: Uses hardware acceleration where validated (e.g. `hevc-smart`, `mpeg2-smart`, `hevc-videotoolbox`, `stream-copy`, `h264`, `ffv1`) and cross-filesystem safe atomic publishing (works on APFS, NTFS, ext4, and exFAT external drives).

## 4. Dual Edition System (`External` vs `Internal`)

Controlled via MSBuild property `-p:AutoCutEdition=External` (default) or `-p:AutoCutEdition=Internal` (with matching compile-time constant `AUTOCUT_INTERNAL` and runtime `EditionProfile`):

- **External Edition**: Clean public release UI, standard naming templates, strict license compliance, zero internal debug/training chrome.
- **Internal Edition**: Unlocks Model Training & Dataset Exporter, Raw JSONL Diagnostic Inspector, Benchmark & Provider Telemetry, Experimental Detectors, and internal team release presets (`buguibgi`).
