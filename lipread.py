"""Windows file picker and command line for local lip reading."""

import argparse
import math
import sys
from pathlib import Path


def choose_file():
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    try:
        filename = filedialog.askopenfilename(
            title="Выберите видео с английской речью",
            filetypes=[
                ("Видео", "*.mp4 *.mov *.mkv *.webm *.avi *.m4v"),
                ("Все файлы", "*.*"),
            ],
        )
        return Path(filename) if filename else None
    finally:
        root.destroy()


def save(path: Path, lines: list[str]):
    for n in range(1, 10000):
        suffix = "" if n == 1 else f"-{n}"
        target = path.with_name(f"{path.stem}.lips{suffix}.txt")
        try:
            with target.open("x", encoding="utf-8") as out:
                out.write("\n".join(lines) + "\n")
            return target
        except FileExistsError:
            continue
    raise OSError("Слишком много файлов с одним именем.")


def main():
    parser = argparse.ArgumentParser(description="Прочитать английскую речь по губам.")
    parser.add_argument("video", nargs="?", type=Path)
    parser.set_defaults(full=False)
    if (Path(__file__).parent / "verify/full_model.py").is_file():
        parser.add_argument(
            "--full", action="store_true", help="Полная модель Auto-AVSR"
        )
    parser.add_argument("--start", type=float, default=0, help="Начало в секундах")
    parser.add_argument("--duration", type=float, help="Длина отрывка в секундах")
    args = parser.parse_args()
    if not math.isfinite(args.start) or args.start < 0:
        parser.error("Начало должно быть не меньше нуля.")
    if args.duration is not None and (
        not math.isfinite(args.duration) or args.duration <= 0
    ):
        parser.error("Длина должна быть больше нуля.")
    path = args.video or choose_file()
    if path is None:
        return 0
    if not path.is_file():
        parser.error(f"Нет файла {path}")
    print("Читаю по губам. Английский язык. Звук отключён.", flush=True)
    decoder = None
    if args.full:
        from verify.full_model import decoder as make_decoder

        decoder = make_decoder()
    from reader import read_video

    disclaimer = "Версия модели. Возможны ошибки. Не используйте как точную цитату."
    if args.full:
        disclaimer += " Auto-AVSR может додумать целую фразу по нескольким словам."
    lines = [disclaimer, ""]
    print(disclaimer, flush=True)
    recognized = False
    for begin, end, text in read_video(
        path, args.start, args.duration, clip_decoder=decoder
    ):
        if text is None:
            text = "[Нужен более длинный кадр с одним хорошо видимым лицом.]"
        elif not text:
            text = "[Не удалось разобрать слова.]"
        else:
            recognized = True
        line = f"{begin:.2f}–{end:.2f} с   {text}"
        print(line, flush=True)
        lines.append(line)
    if not recognized:
        print("Нет результата. Попробуйте 5–10 секунд с лицом крупным планом.")
        return 1
    print(f"Текст сохранён в {save(path, lines).resolve()}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Ошибка — {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
