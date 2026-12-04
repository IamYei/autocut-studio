# Third-Party Licenses & Release Compliance Guide

AutoCut is designed for both **External (Public Release)** and **Internal (Studio/Dev)** distribution across Windows, macOS, and Linux. This document inventories every runtime, library, and model used by AutoCut along with its license obligations.

## 1. Desktop UI & .NET Layer (`desktop/`)

| Component | License | Link / Notes | Redistribution Obligations |
| --- | --- | --- | --- |
| **Avalonia UI** (`Avalonia`, `Avalonia.Desktop`, `Avalonia.Themes.Fluent`, `Avalonia.Fonts.Inter`, `Avalonia.Headless`) | **MIT** | https://github.com/AvaloniaUI/Avalonia | Retain copyright and MIT license notice. Commercial & closed-source friendly. |
| **CommunityToolkit.Mvvm** | **MIT** | https://github.com/CommunityToolkit/dotnet | Retain MIT license notice. |
| **SkiaSharp / Skia** (via Avalonia) | **MIT / BSD-3-Clause** | https://github.com/mono/SkiaSharp | Retain copyright notices. |
| **xUnit** (tests only, not shipped) | **Apache-2.0** | https://xunit.net | Dev/test dependency only. |

## 2. Media & Hardware Decoding Layer

| Component | License | Integration Mode | Release Compliance Checklist |
| --- | --- | --- | --- |
| **FFmpeg / FFprobe** | **LGPL v2.1+** (default build) or **GPL v2/v3** (if built with `--enable-gpl` / `libx264` / `libx265`) | **External process invocation (`ffmpeg`/`ffprobe` CLI)** via process boundary | - **External (Public) Release**: Prefer LGPL-only build (hardware encoders: VideoToolbox, NVENC, QSV, AMF, MediaFoundation, VA-API + OpenH264 / FFV1 / FLAC / native AAC) to avoid GPL obligations on the installer, OR if shipping a GPL FFmpeg binary (`libx264`/`libx265`), distribute it as a separate executable with full GPLv2/v3 notice and exact FFmpeg source/build-script offer (keeping AutoCut itself independent over CLI).<br>- Never statically link GPL FFmpeg libraries into proprietary binaries. |
| **libmpv** | **LGPL v2.1+** (when compiled with `--enable-lgpl` and LGPL FFmpeg) or **GPL v2+** | **Dynamic runtime loading (`NativeLibrary.TryLoad`)** with graceful fallback | - AutoCut loads `libmpv` dynamically at runtime (`libmpv-2.dll`, `libmpv.2.dylib`, `libmpv.so.2`).<br>- If bundling `libmpv` in the External Release, build `libmpv` with LGPL configuration (`-Dgpl=false`) and LGPL FFmpeg so users can relink/replace the shared library as required by LGPL v2.1.<br>- If `libmpv` is absent on the host, AutoCut automatically falls back to exact source-frame preview without crashing. |

## 3. Python AI Sidecar & Bundled Models (`autocut/`, `programs/`)

| Component | License | Location / Source | Obligations |
| --- | --- | --- | --- |
| **Python Runtime** | **PSF License** | https://www.python.org/psf/license/ | Retain PSF license notice when bundling embedded Python. |
| **NumPy** | **BSD-3-Clause** | https://numpy.org | Retain BSD-3-Clause notice. |
| **Pillow (PIL)** | **MIT-CMU / HPND** | https://python-pillow.org | Retain Pillow license notice. |
| **OpenCV (`opencv-python-headless`)** | **Apache-2.0** | https://opencv.org | Retain Apache-2.0 notice. |
| **PyAV (`av`)** | **BSD-3-Clause** | https://pyav.org | Retain BSD-3-Clause notice (subject to FFmpeg library license it links against). |
| **ONNX Runtime** | **MIT** | https://onnxruntime.ai | Retain MIT notice. |
| **YAMNet Weights** (`programs/yamnet-audio.onnx`) | **Apache-2.0** | `programs/YAMNet-LICENSE.txt` | Retain Apache-2.0 notice and Google TensorFlow Models attribution. |
| **PP-OCRv4 Korean/English ONNX** (`programs/korean-ocr-det.onnx`, `korean-ocr-rec.onnx`) | **Apache-2.0** | `programs/PP-OCR-LICENSE.txt` (PaddleOCR / RapidOCR) | Retain Apache-2.0 notice and PaddleOCR attribution. |
| **OpenCV Zoo YuNet & SFace** (optional user-supplied face models) | **MIT / Apache-2.0** | https://github.com/opencv/opencv_zoo | Optional offline download; user-managed local directory. |
| **whisper.cpp** (`whisper-cli`, optional) | **MIT** | https://github.com/ggerganov/whisper.cpp | Optional local executable; not required for core workflow. |
| **Stage-Card & Scene Classifier ONNX** (`programs/stage-card.onnx`, `programs/scene-classifier.onnx`) | **MIT (Project Owned)** | Trained locally via `scripts/` | Project-owned weights. |

## 4. Clean-Room & GPL Hygiene Policy

- AutoCut's desktop and backend code are written cleanly from scratch for AutoCut.
- No GPL-licensed source code (such as code from `TSCutter.GUI` or `LosslessCut`) is copied into this repository.
- All third-party license texts and notices are exposed inside the desktop application under **Settings / About → Open Source Licenses**.

## 5. External vs Internal Distribution Checklist

- **External Edition (`AutoCutEdition=External`)**:
  - Verify FFmpeg binary configuration (`ffmpeg -buildconf`) matches the chosen LGPL or separate-GPL redistribution policy.
  - Exclude personal/team release tags as defaults; ship clean standard naming presets.
  - Sign and notarize macOS `.app`/`.dmg`, code-sign Windows installer, publish SHA-256 checksums for Linux packages.
- **Internal Edition (`AutoCutEdition=Internal`)**:
  - Includes model training dataset exporter, raw diagnostic JSONL inspector, benchmark metrics, and internal team release presets.
  - Clearly labeled with `INTERNAL` edition badge and restricted to internal studio use.
