# LipRead

Read English speech from a silent video on your own computer. I asked Astra 6.3 to build the tool and tested it on nine seconds of a White House address.

[**Watch the 26-second comparison**](https://github.com/ficarolls/lipread/raw/refs/heads/main/reel/LipRead-Speech-Pulse.mp4) · [Silent input](demo.mp4) · [Инструкция на русском](README.ru.md)

<a href="https://github.com/ficarolls/lipread/raw/refs/heads/main/reel/LipRead-Speech-Pulse.mp4"><img src="reel/preview.jpg" width="280" alt="LipRead tracking Obama's mouth and displaying its prediction during the silent pass"></a>

## What it got right

**21 of 24 words** matched the [White House transcript](https://obamawhitehouse.archives.gov/the-press-office/2011/05/02/remarks-president-osama-bin-laden) on this clip. The model skipped *that a* and read *darkened* as *started*.

| | Excerpt |
| --- | --- |
| Official transcript | …years ago **that a** bright September day was **darkened** by the worst attack… |
| Prediction | …years ago bright September day was **started** by the worst attack… |

The input is a 9.23-second [clip](demo.mp4) starting 25.35 seconds into the [May 1, 2011 White House recording](https://commons.wikimedia.org/wiki/File:President_Obama_on_Death_of_Osama_bin_Laden_no_watermark.webm). It has no audio track. The comparison video replays the prediction, then brings back the original speech at 0:12. For scoring, we ignore case and punctuation and spell “10” as “ten”.

This is one example with a clear, front-facing speaker. Different words can look alike on the lips. Treat the output as a guess and check it before quoting anyone.

## Try it on Windows

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [FFmpeg](https://ffmpeg.org/download.html) with `ffprobe` on your PATH. The FFmpeg scale filter must support `reset_sar`. Use Python 3.12 with Tk for the file picker. Run these commands in PowerShell.

```powershell
git clone https://github.com/ficarolls/lipread.git
cd lipread
uv sync --frozen --python 3.12
uv run --frozen python setup_models.py
uv run --frozen python -X utf8 lipread.py demo.mp4
```

Setup downloads about 204 MB of model files and verifies their SHA-256 hashes. After setup, inference runs offline on CPU. The Windows launcher and status messages are in Russian. Predictions are in English.

Drag your video onto [LipRead.cmd](LipRead.cmd) or choose a segment in seconds.

```powershell
.\LipRead.cmd "C:\Videos\speech.mp4" --start 30 --duration 9
```

Look for `speech.lips.txt` beside the video. Repeated runs create numbered copies. Timestamps cover each segment. Start with 5–10 seconds of one well-lit face looking toward the camera. Crop out other faces first.

## How it works

[FFmpeg](reader.py) selects the video stream and samples 25 frames per second. MediaPipe locates the face. The reader aligns each frame and passes an 88 × 88 grayscale crop of the mouth to a pretrained visual speech model. It decodes the most likely token at each step and collapses repeats. Long clips use overlapping windows of up to 20 seconds.

Run `uv run --frozen pytest -q` after setup. The tests check that the demo has only a video stream, that adding audio leaves the frames unchanged, and that the reader recognizes phrases in the clip.

## Model and credits

- [eschmechel’s quantized Auto-AVSR model](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) is for **research and non-commercial use only**. [Setup](setup_models.py) downloads the weights separately.
- [Auto-AVSR](https://github.com/mpc001/auto_avsr) by Ma et al., Imperial College London. The reader adapts the preprocessing and uses landmark averages from `20words_mean_face.npy`. [Upstream Apache 2.0 license](Auto-AVSR-LICENSE.txt).
- [MediaPipe BlazeFace](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector) provides the face detector.
