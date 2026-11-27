"""Tests for the Fourier reference implementation and generated data.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import base64
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_data as bd  # noqa: E402


def decode_f32(text: str) -> np.ndarray:
    raw = base64.b64decode(text)
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


class TestTransforms(unittest.TestCase):
    def test_dft_matches_direct_sum(self):
        rng = np.random.default_rng(7)
        n = 24
        x = rng.normal(size=n) + 1j * rng.normal(size=n)
        got = bd.dft(x)
        want = np.array([
            sum(x[t] * np.exp(-2j * np.pi * k * t / n) for t in range(n))
            for k in range(n)
        ])
        np.testing.assert_allclose(got, want, atol=1e-10)

    def test_fft_matches_dft(self):
        rng = np.random.default_rng(11)
        n = 64
        x = rng.normal(size=n) + 1j * rng.normal(size=n)
        np.testing.assert_allclose(bd.fft(x), bd.dft(x), atol=1e-9)

    def test_fft_length_guard(self):
        with self.assertRaises(ValueError):
            bd.fft(np.zeros(12))

    def test_inverse_roundtrip(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=128)
        y = bd.ifft(bd.fft(x))
        np.testing.assert_allclose(y, x, atol=1e-10)

    def test_parseval(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=64) + 1j * rng.normal(size=64)
        X = bd.fft(x)
        lhs = np.sum(np.abs(x) ** 2)
        rhs = np.sum(np.abs(X) ** 2) / x.size
        self.assertAlmostEqual(lhs, rhs, places=8)

    def test_nyquist_bin(self):
        n = 32
        x = np.array([(-1.0) ** i for i in range(n)])
        X = bd.fft(x)
        self.assertAlmostEqual(X[n // 2].real, n, places=9)
        self.assertAlmostEqual(X[n // 2].imag, 0.0, places=9)
        mask = np.ones(n, dtype=bool)
        mask[n // 2] = False
        self.assertLess(np.max(np.abs(X[mask])), 1e-9)

    def test_bin_mapping(self):
        fs = 8000.0
        n = 8
        f = bd.fftfreq(n, fs)
        np.testing.assert_allclose(f, [0, 1000, 2000, 3000, -4000, -3000, -2000, -1000])
        self.assertEqual(f[n // 2], -fs / 2)

    def test_windows(self):
        n = 64
        r = bd.rect_window(n)
        h = bd.hann_window(n)
        self.assertEqual(r.sum(), n)
        self.assertAlmostEqual(h.sum(), n / 2, places=10)
        self.assertAlmostEqual(h[0], 0.0, places=12)
        # periodic Hann wraps: h[1] == h[-1]
        self.assertAlmostEqual(h[1], h[-1], places=12)
        self.assertTrue(np.all(h >= 0))

    def test_fft2_matches_naive_and_roundtrip(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(8, 8))
        F = bd.fft2(x)
        self.assertEqual(F.shape, (8, 8))
        np.testing.assert_allclose(F, bd.dft2_naive(x), atol=1e-9)
        y = bd.ifft2(F).real
        np.testing.assert_allclose(y, x, atol=1e-10)


class TestGeneratedData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = bd.build_payload()

    def test_fft_check_payload(self):
        check = self.data["fftCheck"]
        n = check["n"]
        x = decode_f32(check["signal"])
        re = decode_f32(check["re"])
        im = decode_f32(check["im"])
        self.assertEqual(x.size, n)
        np.testing.assert_allclose(bd.fft(x), re + 1j * im, atol=1e-5)

    def test_chirp_spectrogram_shape(self):
        spec = self.data["chirp"]["spectrogram"]
        arr = np.frombuffer(base64.b64decode(spec["mag"]), dtype=np.uint8)
        self.assertEqual(arr.size, spec["bins"] * spec["frames"])
        self.assertEqual(spec["bins"], 129)
        self.assertGreater(spec["frames"], 200)
        self.assertGreater(arr.max(), 200)  # a strong ridge is present
        self.assertGreater(arr.mean(), 10)

    def test_chirp_samples(self):
        raw = base64.b64decode(self.data["chirp"]["samples"])
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32767.0
        self.assertEqual(samples.size, 16000)
        self.assertLessEqual(np.max(np.abs(samples)), 1.0)
        self.assertLess(abs(samples[0]), 1e-3)
        self.assertLess(abs(samples[-1]), 1e-3)
        self.assertGreater(np.max(np.abs(samples[1000:2000])), 0.7)

    def test_image_payload(self):
        img = self.data["image"]
        pixels = np.frombuffer(base64.b64decode(img["pixels"]), dtype=np.uint8)
        self.assertEqual(pixels.size, 64 * 64)
        self.assertGreater(pixels.max(), 200)
        self.assertGreater(pixels.min(), 0)

    def test_image_log_spectrum_centred(self):
        img = self.data["image"]
        pixels = np.frombuffer(base64.b64decode(img["pixels"]), dtype=np.uint8)
        pixels = pixels.reshape(64, 64).astype(np.float64)
        F = bd.fft2(pixels)
        mag = np.abs(F)
        logmag = np.log1p(mag)
        ref = np.frombuffer(base64.b64decode(img["spectrum"]), dtype=np.uint8)
        ref = ref.reshape(64, 64)
        got = np.round(np.fft.fftshift(logmag) / img["logMax"] * 255).astype(np.uint8)
        np.testing.assert_array_equal(got, ref)
        # DC sits exactly in the middle after fftshift
        centre = ref[32, 32]
        self.assertEqual(centre, 255)
        self.assertAlmostEqual(img["energy"], float(np.sum(mag ** 2)), delta=1.0)


if __name__ == "__main__":
    unittest.main()
