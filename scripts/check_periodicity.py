#!/usr/bin/env python3
"""Find which spatial periods dominate the background of an assembled mosaic.

Standalone diagnostic. It lives outside src/ and is not part of any release.

Question it answers: is the faint periodic pattern visible at low magnification caused by
the reconstructed reticle bands (period = reticle pitch, about 1 mm) or by intensity
differences between tile columns (period = tile pitch, about 1209 px at 10% overlap)?

Method. It reads one coarse level of the pyramid (the finest one with at most 20 million
pixels per plane), takes the median over short horizontal strips (robust to larvae and
debris), detrends each profile, and averages the power spectra of all strips. Peaks are
reported with their period in full-resolution pixels and an approximate amplitude in gray
levels, and labelled when they fall within 5% of the tile pitch or the reticle pitch.
Reticle lines are tilted by about 1.7 degrees, which is negligible within one strip but
would blur a profile taken over the full height; that is why strips are used.

Usage:
  python check_periodicity.py MOSAIC.ome.tif
  python check_periodicity.py MOSAIC.ome.tif --pixel-size 0.63 --tile-pitch 1208.7
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import tifffile

MAX_PLANE_PIXELS = 20_000_000
NFFT = 16384


def pick_level(levels):
    for lv in levels:
        h, w = lv.shape[-2:]
        if h * w <= MAX_PLANE_PIXELS:
            return lv
    return None


def longest_true_run(mask: np.ndarray) -> tuple[int, int]:
    best = (0, 0)
    start = None
    for i, v in enumerate(np.append(mask, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mosaic")
    ap.add_argument("--plane", type=int, default=0, help="channel to analyse (default 0, brightfield)")
    ap.add_argument("--pixel-size", type=float, default=0.63, help="micrometres per pixel")
    ap.add_argument("--reticle-mm", type=float, default=1.0, help="reticle pitch in millimetres")
    ap.add_argument("--tile-pitch", type=float, default=1208.7, help="tile pitch in full-resolution pixels")
    ap.add_argument("--strip", type=int, default=256, help="strip height in full-resolution pixels")
    ap.add_argument("--top", type=int, default=8, help="number of peaks to report")
    args = ap.parse_args()

    reticle_pitch = args.reticle_mm * 1000.0 / args.pixel_size

    with tifffile.TiffFile(args.mosaic) as tif:
        s = tif.series[0]
        levels = list(s.levels)
        level = pick_level(levels)
        if level is None:
            print("No pyramid level small enough; this file has no usable pyramid.")
            return 1
        full_w = levels[0].shape[-1]
        arr = level.asarray()
        axes = level.axes

    plane = arr[args.plane] if "C" in axes and arr.ndim == 3 else arr
    plane = np.asarray(plane)
    h, w = plane.shape
    scale = full_w / w
    sh = max(8, int(round(args.strip / scale)))
    nonzero = plane[plane > 0]
    gmed = float(np.median(nonzero)) if nonzero.size else 0.0

    print(f"Level shape {plane.shape} (scale {scale:.2f} full-resolution px per level px); "
          f"strip = {sh} level rows; tile pitch {args.tile_pitch:.0f} px; reticle pitch {reticle_pitch:.0f} px")

    acc = np.zeros(NFFT // 2 + 1)
    gains = []
    runs = []
    n_used = 0
    for r in range(0, h - sh + 1, sh):
        prof = np.median(plane[r : r + sh], axis=0).astype(float)
        a, b = longest_true_run(prof > 0.5 * gmed)
        if b - a < 0.5 * w:
            continue
        seg = prof[a:b]
        x = np.arange(seg.size)
        seg = seg - np.polyval(np.polyfit(x, seg, 1), x)
        win = np.hanning(seg.size)
        spec = np.fft.rfft(seg * win, n=NFFT)
        acc += np.abs(spec) ** 2
        gains.append(win.sum())
        runs.append(b - a)
        n_used += 1
    if n_used == 0:
        print("No usable strips (check --plane and that the background is not black).")
        return 1

    power = acc / n_used
    amp = 2.0 * np.sqrt(power) / np.mean(gains)
    freqs = np.fft.rfftfreq(NFFT)
    with np.errstate(divide="ignore"):
        period = np.where(freqs > 0, scale / freqs, np.inf)

    lo, hi = 200.0, 0.5 * np.mean(runs) * scale
    ok = (period >= lo) & (period <= hi)
    idx = [i for i in range(1, len(power) - 1) if ok[i] and power[i] > power[i - 1] and power[i] >= power[i + 1]]
    idx.sort(key=lambda i: power[i], reverse=True)

    chosen: list[int] = []
    for i in idx:
        if all(abs(period[i] - period[j]) / period[j] > 0.05 for j in chosen):
            chosen.append(i)
        if len(chosen) >= args.top:
            break

    def label(p: float) -> str:
        tags = []
        for name, ref in (("tile pitch", args.tile_pitch), ("reticle pitch", reticle_pitch)):
            for div, suffix in ((1, ""), (2, " /2")):
                if abs(p - ref / div) / (ref / div) <= 0.05:
                    tags.append(name + suffix)
        return ", ".join(tags) if tags else ""

    print(f"Strips used: {n_used}")
    print(f"{'period (px)':>12} {'amplitude (gray levels)':>26}   label")
    for i in chosen:
        print(f"{period[i]:12.0f} {amp[i]:26.3f}   {label(period[i])}")

    def band_report(ref: float) -> str:
        m = np.where((period >= 0.95 * ref) & (period <= 1.05 * ref))[0]
        if m.size == 0:
            return "no frequencies in this band"
        i = m[np.argmax(power[m])]
        edge = i in (m[0], m[-1])
        local_max = power[i] > power[i - 1] and power[i] >= power[i + 1]
        distinct = local_max and not edge
        note = "distinct peak" if distinct else "NOT a distinct peak (edge of the band or skirt of a stronger peak)"
        return f"{amp[i]:.3f} gray levels at period {period[i]:.0f} px ({note})"

    print()
    print(f"Within 5% of the tile pitch:    {band_report(args.tile_pitch)}")
    print(f"Within 5% of the reticle pitch: {band_report(reticle_pitch)}")
    print("Noise floor (median amplitude of the spectrum): "
          f"{float(np.median(amp[ok])):.3f} gray levels")
    return 0


if __name__ == "__main__":
    sys.exit(main())
