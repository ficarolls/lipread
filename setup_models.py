"""Restore verified model files on a new machine. Never reads user videos."""

import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

DIRECTORY = Path(__file__).resolve().parent / "models"
BASE = (
    "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/"
    "resolve/9359b251b8d9b8e2d63bada99013bb92eee3b087/"
)
FILES = [
    (
        BASE + "lipread_ctc.int8.onnx",
        "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b",
    ),
    (
        BASE + "tokens.json",
        "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c",
    ),
    (
        "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
    ),
]


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def install():
    DIRECTORY.mkdir(exist_ok=True)
    for url, expected in FILES:
        target = DIRECTORY / url.split("/")[-1]
        if not target.is_file() or checksum(target) != expected:
            print(f"Downloading {target.name}", flush=True)
            with NamedTemporaryFile(dir=DIRECTORY, delete=False) as file:
                temp = Path(file.name)
            try:
                with urlopen(url, timeout=90) as response, temp.open("wb") as file:
                    shutil.copyfileobj(response, file)
                if checksum(temp) != expected:
                    raise ValueError(f"SHA-256 mismatch for {target.name}")
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
        print(f"OK  {target.name}")


if __name__ == "__main__":
    install()
