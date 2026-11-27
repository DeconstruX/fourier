"""Generate web/data.js for the Fourier page.

Everything here is plain NumPy: an iterative radix-2 FFT, a naive DFT for
cross-checking, the chirp example and its STFT, and a small geometric image
with its 2-D spectrum.  The browser recomputes the interactive demos live;
this script only ships the samples that are too large to type into JS.

Usage:
    python scripts/build_data.py
"""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "data.js"


# ───────────────────────────── transforms ─────────────────────────────


def fft(x: np.ndarray) -> np.ndarray:
    """Iterative radix-2 Cooley–Tukey FFT (decimation in time)."""
    a = np.asarray(x, dtype=np.complex128).copy()
    n = a.size
    if n == 0 or n & (n - 1):
        raise ValueError("fft length must be a power of two")

    # bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j |= bit
        if i < j:
            a[i], a[j] = a[j], a[i]

    length = 2
    while length <= n:
        ang = -2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length >> 1
        for start in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[start + k]
                v = a[start + k + half] * w
                a[start + k] = u + v
                a[start + k + half] = u - v
                w *= wlen
        length <<= 1
    return a


def ifft(X: np.ndarray) -> np.ndarray:
    """Inverse DFT with the 1/N convention."""
    X = np.asarray(X, dtype=np.complex128)
    return np.conj(fft(np.conj(X))) / X.size


def dft(x: np.ndarray) -> np.ndarray:
    """Naive O(N^2) DFT, used as the reference implementation."""
    x = np.asarray(x, dtype=np.complex128)
    n = x.size
    k = np.arange(n)
    W = np.exp(-2j * np.pi * np.outer(k, k) / n)
    return W @ x


def dft2_naive(x: np.ndarray) -> np.ndarray:
    n, m = x.shape
    kn = np.arange(n)
    km = np.arange(m)
    Wn = np.exp(-2j * np.pi * np.outer(kn, kn) / n)
    Wm = np.exp(-2j * np.pi * np.outer(km, km) / m)
    return Wn @ x @ Wm.T


def fft2(x: np.ndarray) -> np.ndarray:
    """2-D FFT: transform every row, then every column."""
    x = np.asarray(x, dtype=np.complex128)
    n, m = x.shape
    rows = np.empty_like(x)
    for i in range(n):
        rows[i, :] = fft(x[i, :])
    out = np.empty_like(rows)
    for j in range(m):
        out[:, j] = fft(rows[:, j])
    return out


def ifft2(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.complex128)
    n, m = X.shape
    return np.conj(fft2(np.conj(X))) / (n * m)


def fftfreq(n: int, fs: float = 1.0) -> np.ndarray:
    """Signed frequency of bin k: k*fs/n below Nyquist, (k-n)*fs/n above."""
    k = np.arange(n)
    return np.where(k < (n + 1) // 2, k, k - n) * fs / n


# ───────────────────────────── windows ─────────────────────────────


def rect_window(n: int) -> np.ndarray:
    return np.ones(n)


def hann_window(n: int) -> np.ndarray:
    """Periodic Hann: sum(w) = n/2, so amplitudes stay easy to read."""
    t = np.arange(n)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * t / n)


# ───────────────────────────── examples ─────────────────────────────


def make_chirp(fs: int = 8000, duration: float = 2.0,
               f0: float = 180.0, f1: float = 3400.0,
               amp: float = 0.8) -> np.ndarray:
    """Linear chirp plus a 20 ms fade so playback does not click."""
    t = np.arange(int(round(fs * duration))) / fs
    phase = 2.0 * np.pi * (f0 * t + 0.5 * (f1 - f0) / duration * t * t)
    x = amp * np.sin(phase)
    fade = int(0.02 * fs)
    env = np.ones_like(x)
    env[:fade] = np.linspace(0.0, 1.0, fade)
    env[-fade:] = np.linspace(1.0, 0.0, fade)
    return x * env


def spectrogram(x: np.ndarray, frame: int = 256, hop: int = 64,
                fs: int = 8000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """|STFT| in dB, one column per frame.

    Magnitudes are scaled by 2/sum(w) so a full-scale sine sits near 0 dB.
    """
    w = hann_window(frame)
    frames = 1 + (len(x) - frame) // hop
    mag = np.empty((frame // 2 + 1, frames))
    for i in range(frames):
        seg = x[i * hop:i * hop + frame] * w
        X = fft(seg)
        mag[:, i] = 2.0 * np.abs(X[:frame // 2 + 1]) / w.sum()
    db = 20.0 * np.log10(np.maximum(mag, 1e-8))
    return mag, db, w


def make_image(n: int = 64) -> np.ndarray:
    """A small geometric test image: disk, square outline, bar, stripes."""
    y, x = np.mgrid[0:n, 0:n]
    img = np.full((n, n), 14.0)

    # filled disk
    disk = (x - 20.0) ** 2 + (y - 22.0) ** 2 <= 12.0 ** 2
    img[disk] = 225.0

    # square outline
    square = (np.abs(x - 46) <= 10) & (np.abs(y - 45) <= 10)
    square &= ~((np.abs(x - 46) <= 6.5) & (np.abs(y - 45) <= 6.5))
    img[square] = 170.0

    # diagonal bar
    diag = np.abs((y - 6) - 0.55 * (x - 4)) < 2.2
    diag &= (x > 4) & (x < 46) & (y > 4) & (y < 32)
    img[diag] = 245.0

    # horizontal stripes, lower left
    stripes = (y >= 50) & (y < 57) & (x >= 4) & (x < 30) & ((y - 50) // 2 % 2 == 0)
    img[stripes] = 120.0

    return np.clip(img, 0, 255)


def b64_f32(a: np.ndarray) -> str:
    return base64.b64encode(np.asarray(a, dtype="<f4").tobytes()).decode("ascii")


def b64_i16(a: np.ndarray) -> str:
    return base64.b64encode(np.asarray(a, dtype="<i2").tobytes()).decode("ascii")


def b64_u8(a: np.ndarray) -> str:
    return base64.b64encode(np.asarray(a, dtype=np.uint8).tobytes()).decode("ascii")


def build_payload() -> dict:
    # 1) a small transform pair the page cross-checks its JS FFT against
    n_check = 64
    idx = np.arange(n_check)
    check = (0.6 * np.cos(2 * np.pi * 5 * idx / n_check + 0.3)
             + 0.25 * np.sin(2 * np.pi * 13 * idx / n_check))
    check[7] += 0.35
    check_spec = fft(check)

    # 2) chirp and its STFT
    fs = 8000
    chirp = make_chirp(fs=fs)
    _, chirp_db, _ = spectrogram(chirp, 256, 64, fs)
    db_min, db_max = -80.0, 0.0
    q = np.clip((chirp_db - db_min) / (db_max - db_min), 0.0, 1.0)
    chirp_q = np.round(q * 255.0).astype(np.uint8)

    # 3) geometric image and its centred log spectrum
    img = make_image(64)
    F = fft2(img)
    mag = np.abs(F)
    logmag = np.log1p(mag)
    log_max = float(logmag.max())
    spectrum = np.round(np.fft.fftshift(logmag) / log_max * 255.0).astype(np.uint8)
    energy = float(np.sum(mag ** 2))

    payload = {
        "meta": {
            "generator": "scripts/build_data.py",
            "note": "generated, do not edit by hand",
            "chirp_fs": fs,
            "image_size": 64,
        },
        "fftCheck": {
            "n": n_check,
            "signal": b64_f32(check),
            "re": b64_f32(check_spec.real),
            "im": b64_f32(check_spec.imag),
        },
        "chirp": {
            "fs": fs,
            "duration": 2.0,
            "f0": 180.0,
            "f1": 3400.0,
            "amp": 0.8,
            "samples": b64_i16(np.round(chirp * 32767.0)),
            "spectrogram": {
                "frame": 256,
                "hop": 64,
                "bins": int(chirp_q.shape[0]),
                "frames": int(chirp_q.shape[1]),
                "dbMin": db_min,
                "dbMax": db_max,
                "mag": b64_u8(chirp_q),
            },
        },
        "image": {
            "size": 64,
            "pixels": b64_u8(img),
            "spectrum": b64_u8(spectrum),
            "logMax": log_max,
            "energy": energy,
        },
    }
    return payload


def main() -> None:
    payload = build_payload()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    text = (
        "/* Generated by scripts/build_data.py — do not edit by hand. */\n"
        "window.FOURIER_DATA = " + body + ";\n"
    )
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KiB)")

    # a couple of sanity numbers for the terminal
    n = payload["fftCheck"]["n"]
    sig = np.frombuffer(base64.b64decode(payload["fftCheck"]["signal"]), dtype="<f4")
    print(f"fft check: n={n}, max|x|={np.max(np.abs(sig)):.3f}")
    sg = payload["chirp"]["spectrogram"]
    print(f"chirp: {len(base64.b64decode(payload['chirp']['samples'])) // 2} samples, "
          f"stft {sg['bins']}x{sg['frames']}")
    print(f"image: 64x64, energy={payload['image']['energy']:.1f}")


if __name__ == "__main__":
    main()
