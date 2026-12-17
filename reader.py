"""Local English visual speech recognition. Only video frames enter the pipeline."""

import json
import subprocess
from itertools import pairwise
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).resolve().parent / "models"
FPS = 25
WINDOW = 500
CONTEXT = 25
# Eye, eye, nose and mouth group means from Auto-AVSR's 20words_mean_face.npy.
REFERENCE = np.array(
    [[102.074, 94.272], [156.361, 93.578], [129.004, 135.903], [129.313, 157.823]],
    dtype=np.float32,
)


def frames(path: Path, start: float, duration: float | None):
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-protocol_whitelist",
        "file,pipe",
        "-ss",
        str(start),
        "-i",
        str(path.resolve()),
        "-map",
        "0:V:0",
        "-an",
        "-sn",
        "-dn",
    ]
    if duration is not None:
        command.extend(["-t", str(duration)])
    # FFmpeg writes one P6 header per frame. Keep aspect ratio, also for phone videos.
    command.extend(
        [
            "-vf",
            "fps=25,scale=768:768:force_original_aspect_ratio=decrease:reset_sar=1",
            "-pix_fmt",
            "rgb24",
            "-c:v",
            "ppm",
            "-f",
            "image2pipe",
            "pipe:1",
        ]
    )
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        pipe = proc.stdout
        assert pipe is not None
        try:
            while header := pipe.readline():
                if header != b"P6\n":
                    raise ValueError("FFmpeg вернул неизвестный формат кадра.")
                w, h = map(int, pipe.readline().split())
                if pipe.readline() != b"255\n":
                    raise ValueError("Нужны кадры RGB с глубиной 8 бит.")
                data = pipe.read(w * h * 3)
                if len(data) != w * h * 3:
                    raise ValueError("Видеофайл оборвался на середине кадра.")
                yield np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
            if proc.wait():
                raise ValueError("FFmpeg не смог прочитать видео.")
        finally:
            if proc.poll() is None:
                proc.kill()


def locate(detector, rgb):
    h, w = rgb.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    faces = detector.detect(image).detections
    if not faces and w != h:
        # A centred speaker can be too small for BlazeFace on wide shots.
        side = min(h, w)
        x, y = (w - side) // 2, (h - side) // 2
        points = locate(detector, rgb[y : y + side, x : x + side].copy())
        return None if points is None else points + np.array([x, y], np.float32)
    if len(faces) != 1:
        return None
    pts = np.array([(p.x * w, p.y * h) for p in faces[0].keypoints[:4]], np.float32)
    if np.linalg.norm(pts[1] - pts[0]) < 20:
        return None
    return pts


def interpolate(points):
    valid = [i for i, p in enumerate(points) if p is not None]
    if len(valid) < len(points) * 0.8 or not valid:
        return None
    if max(np.diff([-1, *valid, len(points)])) > 7:
        return None
    result = np.empty((len(points), 4, 2), np.float32)
    result[: valid[0] + 1] = points[valid[0]]
    for a, b in pairwise(valid):
        result[b] = points[b]
        for j in range(a + 1, b):
            result[j] = result[a] + (result[b] - result[a]) * ((j - a) / (b - a))
    result[valid[-1] :] = points[valid[-1]]
    return result


def mouth_crops(grays, points):
    crops = []
    for i, gray in enumerate(grays):
        radius = min(6, i, len(points) - 1 - i)
        face = points[i - radius : i + radius + 1].mean(axis=0)
        face += points[i].mean(axis=0) - face.mean(axis=0)
        transform, _ = cv2.estimateAffinePartial2D(face, REFERENCE, method=cv2.LMEDS)
        if transform is None:
            return None
        # Combine face alignment and centre crop in one resampling pass.
        center = transform[:, :2] @ face[3] + transform[:, 2]
        transform[:, 2] += 44 - np.rint(center)
        crops.append(cv2.warpAffine(gray, transform, (88, 88)))
    return np.stack(crops)


def decode(ids, tokens, previous=0):
    pieces = []
    for index in ids:
        if index != previous and index not in (0, len(tokens) - 1):
            pieces.append(tokens[index])
        previous = index
    return "".join(pieces).replace("▁", " ").strip()


def load_model():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(
        str(MODELS / "lipread_ctc.int8.onnx"),
        options,
        providers=["CPUExecutionProvider"],
    )


def predict(model, crops):
    x = (crops.astype(np.float32) / 255 - 0.421) / 0.165
    scores = model.run(["log_probs"], {"video": x[None, None]})[0]
    return scores.argmax(axis=-1)


def windows(samples):
    # Retain one second of context on either side of interior boundaries.
    buf = []
    offset = 0
    lo = 0
    missing = 0
    for sample in samples:
        gap = missing if missing >= 7 else 0
        missing = missing + 1 if sample[1] is None else 0
        if missing == 7:
            # Do not feed an introduction, a cutaway or a lost face into the model.
            end = len(buf) - 6
            if end > lo:
                yield offset, buf[:end], lo, end
            offset += end
            buf = []
            lo = 0
        if missing >= 7:
            continue
        if missing == 0 and not buf and gap:
            yield offset, [], 0, gap
            offset += gap
        if len(buf) == WINDOW:
            yield offset, buf, lo, WINDOW - CONTEXT
            buf = buf[-2 * CONTEXT :]
            offset += WINDOW - 2 * CONTEXT
            lo = CONTEXT
        buf.append(sample)
    if buf:
        yield offset, buf, lo, len(buf)
    elif missing:
        yield offset, [], 0, missing


def read_video(path: Path, start=0.0, duration=None, *, clip_decoder=None):
    tokens = json.loads((MODELS / "tokens.json").read_text(encoding="utf-8"))
    model = None
    options = mp.tasks.vision.FaceDetectorOptions(
        # Low-confidence background detections otherwise interrupt single speakers.
        min_detection_confidence=0.7,
        base_options=mp.tasks.BaseOptions(
            model_asset_buffer=(MODELS / "blaze_face_short_range.tflite").read_bytes()
        ),
    )
    with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
        samples = (
            (cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), locate(detector, rgb))
            for rgb in frames(path, start, duration)
        )
        for offset, buf, lo, hi in windows(samples):
            begin = start + (offset + lo) / FPS
            end = start + (offset + hi) / FPS
            if not buf or hi - lo < 12:
                yield begin, end, None
                continue
            grays, landmarks = zip(*buf)
            points = interpolate(landmarks)
            if points is None:
                yield begin, end, None
                continue
            crops = mouth_crops(grays, points)
            if crops is None:
                yield begin, end, None
                continue
            if clip_decoder is not None:
                # Sequence decoding has no per-frame token timestamps. Exclude
                # context already transcribed by the adjacent windows.
                yield begin, end, clip_decoder(crops[lo:hi])
                continue
            if model is None:
                model = load_model()
            ids = predict(model, crops)
            yield begin, end, decode(ids[lo:hi], tokens, ids[lo - 1] if lo else 0)
