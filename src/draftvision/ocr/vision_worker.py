"""Isolated macOS Apple Vision (`ocrmac`) worker process (T-0247).

Running `ocrmac.OCR(...).recognize(px=True)` in a dedicated child process lets
`AppleVisionEngine` drain Objective-C autorelease pools after every read and
restart the worker into a fresh OS process whenever Apple Vision stops
returning results late in long runs.
"""

from __future__ import annotations

import contextlib
import pickle
import struct
import sys
from typing import Any, List, Tuple

import cv2
import numpy as np
from PIL import Image


def _read_exact(stream: Any, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


def _autorelease_ctx() -> Any:
    try:
        import objc

        return objc.autorelease_pool()
    except Exception:
        return contextlib.nullcontext()


def _recognize_crop(req: dict[str, Any]) -> List[Tuple[str, float, Tuple[float, float, float, float]]]:
    from ocrmac import ocrmac

    shape = tuple(req["shape"])
    arr = np.frombuffer(req["bytes"], dtype=np.dtype(req["dtype"])).reshape(shape)
    upscale = float(req["upscale"])
    img = arr
    if upscale != 1.0:
        img = cv2.resize(
            img,
            (max(1, int(round(img.shape[1] * upscale))), max(1, int(round(img.shape[0] * upscale)))),
            interpolation=cv2.INTER_CUBIC,
        )
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    with _autorelease_ctx():
        raw = ocrmac.OCR(
            pil_img,
            framework="vision",
            recognition_level=str(req["recognition_level"]),
            confidence_threshold=float(req["confidence_threshold"]),
            detail=True,
            unit=str(req["unit"]),
        ).recognize(px=True)

    inv = 1.0 / upscale
    out: List[Tuple[str, float, Tuple[float, float, float, float]]] = []
    for text, conf, bbox in raw or []:
        cleaned = str(text).strip()
        if not cleaned:
            continue
        x1, y1, x2, y2 = (float(v) * inv for v in bbox)
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        out.append((cleaned, float(conf), (max(0.0, x1), max(0.0, y1), bw, bh)))
    out.sort(key=lambda item: (round(item[2][1] / 12.0), item[2][0]))
    return out


def main() -> int:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        hdr = _read_exact(stdin, 4)
        if not hdr:
            return 0
        (length,) = struct.unpack(">I", hdr)
        payload = _read_exact(stdin, length)
        if not payload:
            return 0
        req = pickle.loads(payload)
        if req.get("cmd") == "quit":
            return 0
        try:
            boxes = _recognize_crop(req)
            resp: Tuple[str, Any] = ("ok", boxes)
        except Exception as exc:
            resp = ("err", f"{type(exc).__name__}: {exc}")
        encoded = pickle.dumps(resp, protocol=pickle.HIGHEST_PROTOCOL)
        stdout.write(struct.pack(">I", len(encoded)))
        stdout.write(encoded)
        stdout.flush()


if __name__ == "__main__":
    raise SystemExit(main())
