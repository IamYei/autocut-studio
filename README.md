# AutoCut backend

The local Python backend exposes a frame index, Music Bank and Inkigayo detection,
automatic export, and manual review. Ranges use zero-based display-frame coordinates
`[start_frame, end_frame)`. The first frame is included and the end frame is excluded.
Source presentation timestamps determine the corresponding audio interval.

Install the dependencies in `requirements.txt` and make FFmpeg and FFprobe available
on PATH. For the portable analysis path, install ONNX Runtime as described below.

### Stage card inference

The bundled `programs/stage-card.onnx` recognises the tested Inkigayo and Music Bank
title-card layouts in a small crop. Inkigayo uses audio to shortlist proxy frames.
OCR reads selected title and winner crops. Source-frame inspection determines cut points.

Install one ONNX Runtime distribution in the AutoCut environment.

| System | Install | Verify with |
| --- | --- | --- |
| macOS Apple silicon | `python3 -m pip install onnxruntime` | `--vision-backend coreml` |
| Windows or Linux with a compatible NVIDIA GPU | `python3 -m pip install onnxruntime-gpu` and compatible CUDA and cuDNN libraries | `--vision-backend cuda` |
| CPU | `python3 -m pip install onnxruntime` | `--vision-backend cpu` |

`--vision-backend auto` tries Core ML on macOS or CUDA on other systems when
available, then CPU. If ONNX Runtime is absent, `auto` uses the original
programme graphic rules. Select `--vision-backend legacy` to use those rules
directly. Explicit accelerator selections fail if their provider cannot initialise.
`vision.providers` lists the session's registered providers. An accelerated session
may still execute parts of the model on the CPU. HEVC smart render currently depends
on macOS. The CUDA inference path still requires an end-to-end test on NVIDIA hardware.

The 41,439-byte model was trained on weak labels from cached proxy frames of
Music Bank 1315 and Inkigayo 1333. To train from reviewed card spans or detector
output, put `frames/` and `detections.json` in each episode folder. Install PyTorch
and ONNX in a training environment, then run from the repository directory.

```sh
python3 -m scripts.train_stage_card /tmp/stage-card.onnx \
  "music-bank=$music_bank_work" "inkigayo=$inkigayo_work"
```

Keep whole episodes separate for evaluation. Measure whether the resulting clips
cover each performance and whether the cut points match reviewed source frames.

### Inkigayo audio backends

`--audio-backend auto` uses Apple SoundAnalysis when macOS and `swiftc` are available
and uses the bundled YAMNet ONNX classifier otherwise. Use `--audio-backend yamnet`
to exercise the portable path on any host. It runs on the ONNX Runtime CPU provider
and reads FFmpeg-resampled audio on the same frame clock as the vision classifier.
The report identifies the selected audio backend. Its cached scores are keyed by
source, audio stream, video origin and model hash.

On Windows and Linux install ONNX Runtime. For frame-exact exports use `--codec h264`
or `--codec ffv1`. The portable backend has been exercised on the macOS development
host. Run the same commands on Windows and Linux to validate the platform setup.

The audio network uses Google's [YAMNet weights](https://storage.googleapis.com/audioset/yamnet.h5)
from [TensorFlow Models](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet).
The ONNX export folds batch normalization and retains six AudioSet classes.
The original license is in `programs/YAMNet-LICENSE.txt`. With `h5py`, `onnx`, and
NumPy installed, rebuild it using `python3 -m scripts.export_yamnet yamnet.h5 programs/yamnet-audio.onnx`.

### Korean and English OCR

`--ocr-backend auto` uses Apple Vision on macOS when `swiftc` is available and
otherwise uses the bundled PP-OCRv4 models on the ONNX Runtime CPU provider. The
portable engine works offline. Both engines read only the crops queued by the
broadcast detector. The OCR backend is recorded in the analysis and auto-export
reports. Portable OCR can drop spaces or misread stylized text, so review titles
before using them as archival metadata.

```sh
python3 -m autocut --work "$work" analyze "$source" \
  --audio-backend yamnet --vision-backend cpu --ocr-backend portable
```

To use a different engine, supply `--ocr-command`. The executable accepts one
JSON object per image (`id`, `path`) and emits one result per job (`id`, `lines`,
optional `error`). Each line carries `text` and may include normalized `x`, `y`
and `confidence`. Here `x` is the left edge and `y` is the vertical center from
the bottom of the image.

`programs/korean-ocr-det.onnx` and `programs/korean-ocr-rec.onnx` are the [PP-OCRv4 ONNX exports distributed by RapidOCR](https://www.modelscope.cn/models/RapidAI/RapidOCR/files). The detector uses the common text model and the recognizer uses the Korean model, which includes Latin characters. The upstream PaddleOCR license is in `programs/PP-OCR-LICENSE.txt`.

### Live progress

```sh
python3 -m autocut --work "$work" analyze "$source" \
  --vision-backend auto --progress-jsonl "$work/analysis-events.jsonl"
```

Create the parent directory before running this command and use a fresh event filename
for each run. The output file receives one `autocut.progress.v1` JSON object per line,
with `phase`, `status` and elapsed `run_seconds`. The final report stays on stdout.
`auto` accepts the same option.

- For a timeline, use `audio.music_windows_seconds` for Inkigayo music candidates,
  `title_scan.sampled_seconds` for actual inference sample positions, and the final
  `analysis` candidates for source-frame boundaries. A gap in title samples means
  that the title classifier skipped that part of the source.
- Within a clip, the Inkigayo `ocr` events give proxy crop boxes, results and cache
  counts. The `boundaries` events show the search windows, audio anchors and chosen
  frames when available. Music Bank reports its title reads and stage search windows.
- `export_clip` reports a planned output path and its validated frame count or failure.
  `analysis_seconds` measures recognition after indexing. `export_seconds` separately
  measures rendering and validation. The index phase can be timed from its events.

## Automatic cutting and naming

```sh
python3 -m autocut --work "$work" auto "$source" "$output" \
  --kind stage --kind award --kind encore --codec mpeg2-smart --audio-codec aac \
  --speech-model "$whisper_model"
```

Choose the categories to export with repeated `--kind` options. The command
scans the source and exports ranges it can place on the frame index. The JSON
report lists outputs, requested categories with no candidates, and candidates
with missing or overlapping boundaries. Unnamed ranges use the segment ID.
The source media and category settings are sufficient to start the scan.
An output failure is reported by clip ID. Repeat `--clip` to retry the affected
IDs, with the same source and recognition settings.

For the tested Music Bank layout, the award detector reads the candidate
scoreboard and checks its winner against the reveal banner or encore overlay.
The optional `--speech-model` uses `whisper-cli` and a local multilingual
whisper.cpp model to place the start near the host's ranking announcement.
Without the speech model, the start uses the stage-wide shot before the
presenters, which can include preceding MC commentary. The award ends at the
return to the closing presenters. The award and the encore are separate clips.

Files with `Inkigayo` or `인기가요` in the name use a separate
audio-led detector. The selected classifier scores the audio first. The detector
looks for title cards near sustained music and scores possible performance
ends against nearby music, speech and applause. It refines the cut on source
frames. When a stage graphic persists below a changing picture, it can extend
the cut to the source-frame transition after the final close-up. Sustained new
speech and the next stage bound that search. OCR reads selected title and winner
crops and a few candidate frames just before the song card. Successful OCR
reads are cached by image and engine hash. The detection report includes
`ocr_submitted`, `ocr_cache_hits`, and `ocr_jobs_without_result`.

```sh
python3 -m autocut --work "$work" auto "$source" "$output" \
  --kind stage --kind award --codec hevc-videotoolbox --audio-codec aac
```

`--kind mc` exports host and guest studio blocks for the tested Inkigayo
layout. Speech gates the search between detected performances and awards.
The studio profile confirms the set, and the chart graphic separates
surrounding blocks. The profile uses reference images from episode 1333.
Short announcements can be missed. `--kind encore` detects a post-award
performance when the winner graphic, presenter handoff and sustained singing
agree. When the recording ends with sustained music, the clip extends to the
last source frame and the report sets `source_ends_during_clip`. A candidate
with an unconfirmed end remains available for review.
Use `--kind mc --codec hevc-smart --audio-codec aac` to export MC only.

`--kind vcr` selects standalone comeback introductions with a recognized graphic
and source-frame transitions. The linked stage starts when the introduction ends.
`--kind ad` selects confirmed commercial blocks between stages. The detector checks
the station watermark departure and return as well as an identified studio segment.
Each category can be selected independently of the stage and MC clips.

The episode 1333 MC-only run exported eight blocks in about 6.5 minutes
with cached analysis inputs. The chart after H1-KEY was excluded between
the two neighboring studio clips. The stage and award detections matched
the preceding run. The MC count has no independently annotated reference.

`hevc-videotoolbox` re-encodes progressive video on macOS and validates every
output frame timestamp. Measure analysis and video export separately.

Use `--codec hevc-smart` for compatible progressive HEVC Matroska sources
on macOS. This mode requires a 1 ms source clock, 8-bit or 10-bit 4:2:0 video
and usable random access points with in-band VPS, SPS and PPS. It copies
interior video packets, encodes the boundary frames with VideoToolbox and
validates the decoded output against the source frame index. Audio follows
the selected export codec. An incompatible range fails validation or preflight.

The Inkigayo 1333 run produced 17 stages and one award clip in about 17 minutes
from cached analysis inputs, including recognition and output validation.
It copied 177,394 source video packets and re-encoded 1,122 boundary frames.
Every copied packet was independently compared to the source by SHA-256.
These checks measure the accuracy of export for the detected boundaries.
Only selected boundaries have been visually checked against the broadcast.

AutoCut reads the date, channel and programme from recognised broadcast source
names and reads titles and artists from the video. For example, the award name
is `261120 KBS2 뮤직뱅크 NCT DREAM - 1위 수상 1080i.MPEG2.AAC-buguibgi.mkv`.
`--release-tag` changes the default tag. `--date` overrides the YYMMDD date.
`--mnet-plus-name` applies the `{date}.Mnet Plus.{title}.WEB-DL.{res}.{codec}{tag_suffix}`
template, also selected automatically when the source filename identifies it as
an Mnet Plus WEB-DL. The naming preset is independent of scene detection.

`--filename-template` accepts `{date}`, `{broadcast_prefix}`, `{title}`
(artist and clip label when available), `{artist}`, `{label}`, `{kind}`,
`{id}`, `{res}`, `{codec}`, `{audio}`, `{audio_suffix}`, `{tag}`, and
`{tag_suffix}`. The output container extension is appended automatically.
Changing the template or export settings regenerates the names on the next
plan or export. `--audio-codec aac` encodes AAC. FLAC is the audio default.

## Reuse a reviewed performance across recordings

Save a stage and its reviewed chapters once, then use the audio reference to locate
the same performance in another recording. The `reference` command creates a new
folder containing a mono audio file and a JSON manifest. The source and timeline
must have the same frame index and fingerprint.

```sh
python3 -m autocut --work "$review_work" reference "$reviewed_source" \
  "$reviewed_timeline" "$reference_folder" --clip hearts2hearts
python3 -m autocut --work "$work" auto "$source" "$output" \
  --performance-references "$reference_folder/references.json" \
  --unit chapter --kind song --codec h264 --audio-codec aac
```

`--kind stage` with the default `--unit segment` selects the complete matched
performance. `--unit chapter --kind song` selects all song chapters. Add `--clip`
to choose one chapter ID from `analyze`. Reference matches are also available in
`draft` for editing. The audio match happens on the source video clock. It
compares the beginning, middle and end, rejects competing placements, and maps
reference boundaries to source frames. The report records each match status.

For a recognized broadcast, add `--merge-references` to run both the usual programme
detector and reference matching in one job. A reference can add a missed stage or
update a matched stage's name, boundaries and chapters. An updated stage retains
its clip ID for selection and linked introductions. A reference that conflicts
with another clip or would detach an introduction can still supply a stage name
and chapters that fit the existing stage range. Competing references and omitted
chapters appear under `reference_matches`. Omit `--merge-references` to use the
reference workflow by itself.

A JSON array can contain multiple references. Each entry contains an `audio`
path relative to the manifest or an absolute local path, optional `artist` and
`title`, and optional `chapters`. Chapters use `kind`, `title`, `start_seconds`
and `end_seconds` relative to the reference. `duration_seconds` can carry the
reviewed picture length when the audio ends slightly earlier. Use at least 18.08
seconds of reference audio. This path is for the same audio edit and tolerates
re-encoding. Alternate arrangements, other mixes and different performance takes
require their own references or a separate detector.

In the MAMA Hearts2Hearts test, a 96 kbps AAC reference made from a reviewed cut
recovered the source stage and all three chapter boundaries in about 1.1 seconds
with an existing source index. The IVE excerpt gave no match. These are two
excerpts and the positive reference came from the same performance.

## Inspection and review

```sh
python3 -m autocut --work "$work" inspect "$source"
python3 -m autocut --work "$work" analyze "$source"
python3 -m autocut --work "$work" draft "$source"
python3 -m autocut --work "$work" preview "$source" 695 --width 960
python3 -m autocut.evaluate "$work/index.json" samples/music-bank-1315.json "$work/detections.json"
python3 -m autocut --work "$work" review "$source" "$confirmed_ranges"
python3 -m autocut --work "$work" plan "$source" samples/music-bank-1315.json "$output" --kind stage --kind encore --codec mpeg2-smart
python3 -m autocut --work "$work" export "$source" samples/music-bank-1315.json "$output" --kind stage --kind encore --codec mpeg2-smart
python3 -m unittest discover -s tests
```

An application can call the same operations on `autocut.service.LocalBackend`.
Detection results contain suggested frames and alternate transition candidates.
Visual evidence separates single-frame cuts from consistent image changes
across a dissolve. Local audio evidence is available when an audio track is present.
The review step accepts the application's confirmed segments as a JSON array.
Batch export validates the complete reviewed timeline and source fingerprint,
then selects the requested types and any explicitly selected IDs.
`draft` converts valid suggestions into a continuous review timeline and fills
the intervals between candidates with `unclassified` segments. Overlapping or
invalid candidates remain in `unresolved_candidates` so a review client can
show the conflict without choosing a boundary silently.
`draft --manual` starts with a single unclassified range for any indexed input.
Each reviewed segment can include a `chapters` array. A chapter has its own
unique `id`, `kind`, `start_frame` and `end_frame` within the parent range.
`plan` and `export` default to parent segments. For individual songs or speeches,
use `--unit chapter --kind song --clip song-02` with the corresponding chapter
type and ID.
The `preview` response includes a base64 PNG and its source frame number and
presentation timestamp. It deinterlaces the preview by default. Use
`--keep-fields` to view the two fields together as stored in the source frame.
Export plans list the source ranges copied or encoded and the output codec
for each audio track. MPEG-2 preflight checks packet order and coverage in the
copy region, so the reported ranges account for open-GOP frames at the end.
`cut`, `plan` and `export` accept repeated `--audio-stream` arguments using
the stream indices from `inspect`. The output follows the specified order.
By default all source audio tracks are included. Use `--no-audio` for video only.
For broadcast-style filenames, use `review --broadcast-prefix "261120 KBS2 뮤직뱅크"`
and supply `artist` and `filename_label` on the reviewed segments. The 1315
manifest already contains these fields. The filename ends with the planned
video and audio formats, followed by `.mkv`.

## Optional local face library

Provide the OpenCV Zoo YuNet `face_detection_yunet_2023mar.onnx` and SFace
`face_recognition_sface_2021dec.onnx` model files in a local directory. AutoCut
uses a hash of each model file to bind the library to the model versions.
[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
· [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)

```sh
python3 -m autocut.faces --library "$library" --models "$models" add-person artist-id "Artist Name" "별명"
python3 -m autocut.faces --library "$library" --models "$models" enroll-image "$photo" artist-id sample-01
python3 -m autocut.faces --library "$library" --models "$models" enroll-frame "$source" artist-id sample-02 --work "$work" --frame "$frame"
python3 -m autocut.faces --library "$library" --models "$models" scan "$source" --work "$work" --start-frame "$start" --end-frame "$end"
```

Use `--face` to indicate the left-to-right face number in a group image.
The local SQLite file stores aliases, confirmed sample crops and embeddings.
`list`, `edit-person`, `merge` and `remove` manage these records. Each scan
reports candidate identities with source frame numbers and the library revision.
Suggestions require review. The initial cosine score and margin thresholds have
only been smoke-tested. Stage detection runs independently of this library.

## Music Bank 1315 validation

The reviewed timeline in `samples/music-bank-1315.json` covers all 133,748 frames.
It includes 18 stage performances and a broadcast encore, alongside the MC,
interviews, chart graphics, introductions, previews and closing cards.
Dissolves and attached introductions have editorial boundary choices. The
reviewed show was also the tuning sample, so its detection measurements are
sample-specific.

The Music Bank detector found candidates for all 19 performances in this
sample. The current run placed all 19 starts and all 19 ends within 0.5
seconds of the reviewed timeline, so `boundary_matched_count` is 19.
Maximum absolute deviations were 0.133467 seconds at the start and
0.367033 seconds at the end.
`matched_count` measures candidate identity matched by the title card or
encore overlay. `boundary_matched_count` measures candidates whose start and
end both fall within the configured tolerance.
The CLI can export these candidates directly. Independent samples are needed
to measure accuracy for other episodes and programme layouts.

A visual check on two UHD extracts of Music Bank 1305 found two performance
candidates in each extract. In 1305-12, the updated detector suggests
191.074 seconds at the transition from Hearts2Hearts to the next introduction,
and 361.528 seconds during the dissolve from KiiiKiii to the presenters.
The latter uses source frames to match the left side of the studio set.
The extracts have no independently annotated frame ranges for measuring
precision, recall or boundary error.

On the macOS verification machine, the 19 reviewed stage and encore ranges
exported to MKV in 3 minutes 34 seconds with the source index already cached.
The MPEG-2 path copied 104,788 original picture packets and re-encoded 306
boundary frames. Across all 41 exported segments, the decoded video frame
count totaled 133,748. All 133,082 copied MPEG-2 picture packets and the
24-bit decoded audio were compared to their corresponding source intervals.
The 666 boundary frames were re-encoded. MPEG-2 smart
rendering currently accepts the tested 1920x1080 top-field-first broadcast
layout. Audio tracks are decoded and trimmed into FLAC by default, with AAC
available as an export option. FFV1 and H.264 are
available as explicit full-encode modes.
