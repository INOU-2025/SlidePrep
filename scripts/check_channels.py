#!/usr/bin/env python3
"""Check how a two-channel TIFF declares its channels and how Bio-Formats reads them.

Standalone diagnostic. It lives outside src/ and is not part of any release.

It reports, per file:
  1. what tifffile sees (format, axes, shape, declared C/Z/T sizes, pyramid levels);
  2. what Bio-Formats sees (SizeC, SizeT, SizeZ, dimension order and its certainty),
     by running `showinf -nopix` if a path to it is given;
  3. simple intensity statistics for each plane, read from the coarsest pyramid level
     (or from the whole image when it is small), so the two planes can be told apart.

With --crop, it also compares the planes pixel by pixel against the same region of the
original, which tests that the dimension swap relabelled the data without changing it.

Usage:
  python check_channels.py ORIGINAL.ome.tif
  python check_channels.py ORIGINAL.ome.tif SWAPPED.tif --showinf ~/Downloads/bftools/showinf
  python check_channels.py ORIGINAL.ome.tif SWAPPED.tif --full
  python check_channels.py ORIGINAL.ome.tif SWAPPED.tif --crop X Y W H

Use --full when the swapped file was made from the whole original (no crop in Fiji).
--crop takes the same four numbers as the Bio-Formats "Crop on import" dialog in Fiji
(X coordinate, Y coordinate, Width, Height), in full-resolution pixels of the original.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

import numpy as np
import tifffile

MAX_PIXELS_NO_PYRAMID = 2_500_000_000  # do not load more than this when there is no pyramid
STATS_SUBSAMPLE_TARGET = 20_000_000  # pixels per plane used for the statistics


# --------------------------------------------------------------------------- tifffile view
def describe_tifffile(path: str) -> dict:
    info: dict = {"path": path}
    with tifffile.TiffFile(path) as tif:
        s = tif.series[0]
        info["is_ome"] = bool(tif.is_ome)
        info["is_imagej"] = bool(tif.is_imagej)
        info["n_series"] = len(tif.series)
        info["axes"] = s.axes
        info["shape"] = tuple(s.shape)
        info["dtype"] = str(s.dtype)
        try:
            info["n_levels"] = len(s.levels)
        except Exception:
            info["n_levels"] = 1

        declared: dict = {}
        xml = tif.ome_metadata if tif.is_ome else None
        if xml:
            for key in ("SizeC", "SizeZ", "SizeT"):
                m = re.search(rf'{key}="(\d+)"', xml)
                if m:
                    declared[key] = int(m.group(1))
            m = re.search(r'DimensionOrder="(\w+)"', xml)
            if m:
                declared["DimensionOrder"] = m.group(1)
        elif tif.is_imagej:
            ij = tif.imagej_metadata or {}
            declared["SizeC"] = int(ij.get("channels", 1))
            declared["SizeZ"] = int(ij.get("slices", 1))
            declared["SizeT"] = int(ij.get("frames", 1))
        info["declared"] = declared
    return info


# ------------------------------------------------------------------------ Bio-Formats view
def describe_bioformats(path: str, showinf: str | None) -> dict | None:
    if not showinf:
        return None
    showinf = os.path.expanduser(showinf)
    if not os.path.exists(showinf):
        return {"error": f"showinf not found at {showinf}"}
    try:
        out = subprocess.run([showinf, "-nopix", path], capture_output=True, text=True, timeout=300)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"could not run showinf: {exc}"}
    text = out.stdout
    block = text.split("Series #0", 1)[-1]
    info: dict = {}
    m = re.search(r"(\w+Reader)\s+initializing", text)
    if m:
        info["reader"] = m.group(1)
    for key in ("SizeZ", "SizeC", "SizeT"):
        m = re.search(rf"^\s*{key}\s*=\s*(\d+)", block, flags=re.M)
        if m:
            info[key] = int(m.group(1))
    m = re.search(r"Dimension order\s*=\s*(\w+)(?:\s*\((\w+)\))?", block)
    if m:
        info["DimensionOrder"] = m.group(1)
        info["certainty"] = m.group(2) or "n/a"
    m = re.search(r"Image count\s*=\s*(\d+)", block)
    if m:
        info["image_count"] = int(m.group(1))
    if "SizeC" not in info:
        info["error"] = "could not parse showinf output"
    return info


# ----------------------------------------------------------------------- plane statistics
def _split_planes(arr: np.ndarray, axes: str) -> tuple[np.ndarray, str] | tuple[None, str]:
    """Return (planes[n, Y, X], axis_name) for the axis that holds the two planes."""
    for ax in ("C", "T", "Z"):
        if ax in axes and arr.shape[axes.index(ax)] > 1:
            moved = np.moveaxis(arr, axes.index(ax), 0)
            rest = moved.shape[1:]
            if np.prod(rest[:-2]) != 1:
                return None, f"extra non-singleton axes in {axes}"
            return moved.reshape((moved.shape[0],) + rest[-2:]), ax
    return None, f"no multi-plane axis in {axes}"


def plane_stats(path: str) -> dict:
    with tifffile.TiffFile(path) as tif:
        s = tif.series[0]
        try:
            levels = list(s.levels)
        except Exception:
            levels = [s]
        level = levels[-1]
        npix = int(np.prod(level.shape))
        if len(levels) == 1 and npix > MAX_PIXELS_NO_PYRAMID:
            return {"skipped": f"no pyramid and {npix:,} pixels; not loaded"}
        arr = level.asarray()
        planes, ax = _split_planes(arr, level.axes)
        if planes is None:
            return {"skipped": ax}
        step = 1
        per_plane = planes.shape[1] * planes.shape[2]
        if per_plane > STATS_SUBSAMPLE_TARGET:
            step = int(np.ceil(np.sqrt(per_plane / STATS_SUBSAMPLE_TARGET)))
        sub = planes[:, ::step, ::step]
        stats = []
        for i, p in enumerate(sub):
            stats.append(
                {
                    "plane": i,
                    "mean": float(p.mean()),
                    "std": float(p.std()),
                    "p1": float(np.percentile(p, 1)),
                    "p99": float(np.percentile(p, 99)),
                }
            )
        out = {"level_shape": tuple(level.shape), "level_axes": level.axes, "plane_axis": ax,
               "planes": stats, "subsample_step": step}
        if len(sub) >= 2:
            out["planes_identical"] = bool(np.array_equal(sub[0], sub[1]))
        return out


# ------------------------------------------------------------------- pixel-level comparison
def read_crop_original(path: str, x: int, y: int, w: int, h: int) -> np.ndarray:
    """Read only the crop from full resolution, without loading the whole mosaic.

    Uses tifffile's zarr view, as the rest of the repository does. That needs a tifffile
    and a zarr version that belong together (the repository pins tifffile 2024.12.12 with
    zarr 2.18.3). If the pairing is wrong, small images fall back to a full read.
    """
    with tifffile.TiffFile(path) as tif:
        s = tif.series[0]
        try:
            import zarr

            z = zarr.open(s.aszarr(level=0), mode="r")
        except Exception as exc:  # noqa: BLE001
            npix = int(np.prod(s.shape))
            if npix > MAX_PIXELS_NO_PYRAMID:
                raise RuntimeError(
                    "Could not open the zarr view of the original and it is too large to load "
                    f"({npix:,} pixels). Check that the installed tifffile and zarr versions are "
                    f"compatible (repository pins: tifffile 2024.12.12, zarr 2.18.3). Original error: {exc}"
                ) from exc
            full = s.asarray()
            return full[:, y : y + h, x : x + w] if full.ndim == 3 else full[y : y + h, x : x + w]
        if z.ndim == 3:
            return np.asarray(z[:, y : y + h, x : x + w])
        return np.asarray(z[y : y + h, x : x + w])


def read_all_planes(path: str) -> np.ndarray | None:
    with tifffile.TiffFile(path) as tif:
        s = tif.series[0]
        planes, _ = _split_planes(s.asarray(), s.axes)
        return planes


def _blockwise_compare(a: np.ndarray, b: np.ndarray, block_rows: int = 512) -> dict:
    """Compare two (n, H, W) arrays in row blocks, so no full-size temporaries are created."""
    equal = True
    reverse_equal = a.shape[0] == 2
    max_diff = 0
    for r in range(0, a.shape[1], block_rows):
        aa = a[:, r : r + block_rows]
        bb = b[:, r : r + block_rows]
        if equal and not np.array_equal(aa, bb):
            equal = False
        if reverse_equal and not np.array_equal(aa[::-1], bb):
            reverse_equal = False
        max_diff = max(max_diff, int(np.abs(aa.astype(np.int32) - bb.astype(np.int32)).max()))
    return {"same_order_equal": equal, "same_order_max_abs_diff": max_diff,
            "swapped_order_equal": reverse_equal if a.shape[0] == 2 else None}


def compare_to_original(orig_path: str, swapped_path: str, crop: tuple[int, int, int, int]) -> dict:
    x, y, w, h = crop
    a = read_crop_original(orig_path, x, y, w, h)
    b = read_all_planes(swapped_path)
    if b is None:
        return {"error": "could not read planes of the swapped file"}
    if a.shape != b.shape:
        return {"error": f"shape mismatch: original region {a.shape} vs swapped {b.shape}. "
                         "Check the crop box and the resolution level Fiji opened."}
    res = {"shape": a.shape}
    res.update(_blockwise_compare(a, b))
    if res["swapped_order_equal"] is None:
        del res["swapped_order_equal"]
    return res


def original_full_box(path: str) -> tuple[int, int, int, int]:
    with tifffile.TiffFile(path) as tif:
        h, w = tif.series[0].shape[-2:]
    return (0, 0, int(w), int(h))


# ------------------------------------------------------------------------------- printing
def report(label: str, path: str, showinf: str | None) -> dict:
    print("=" * 78)
    print(f"{label}: {path}")
    print("=" * 78)
    tf = describe_tifffile(path)
    kind = "OME-TIFF" if tf["is_ome"] else ("ImageJ TIFF" if tf["is_imagej"] else "plain TIFF")
    print(f"tifffile    format={kind}  series={tf['n_series']}  axes={tf['axes']}  shape={tf['shape']}  "
          f"dtype={tf['dtype']}  pyramid levels={tf['n_levels']}")
    d = tf["declared"]
    print(f"            declared: SizeC={d.get('SizeC', '?')}  SizeZ={d.get('SizeZ', '?')}  "
          f"SizeT={d.get('SizeT', '?')}  DimensionOrder={d.get('DimensionOrder', 'n/a')}")

    bf = describe_bioformats(path, showinf)
    if bf is None:
        print("Bio-Formats not checked (pass --showinf to enable)")
    elif "error" in bf and "SizeC" not in bf:
        print(f"Bio-Formats {bf['error']}")
    else:
        print(f"Bio-Formats reader={bf.get('reader', '?')}")
        print(f"            SizeC={bf.get('SizeC', '?')}  SizeZ={bf.get('SizeZ', '?')}  "
              f"SizeT={bf.get('SizeT', '?')}  DimensionOrder={bf.get('DimensionOrder', '?')} "
              f"({bf.get('certainty', '?')})  image count={bf.get('image_count', '?')}")

    st = plane_stats(path)
    if "skipped" in st:
        print(f"Planes      skipped: {st['skipped']}")
    else:
        sub = f", statistics on every {st['subsample_step']}th pixel" if st.get("subsample_step", 1) > 1 else ""
        print(f"Planes      read from level shape {st['level_shape']} (axes {st['level_axes']}); "
              f"two-plane axis = {st['plane_axis']}{sub}")
        for p in st["planes"]:
            print(f"            plane {p['plane']}: mean={p['mean']:.1f}  std={p['std']:.1f}  "
                  f"p1={p['p1']:.0f}  p99={p['p99']:.0f}")
        if "planes_identical" in st:
            print(f"            planes identical (on the sampled pixels): {st['planes_identical']}")

    # verdict
    verdict = []
    c, t = d.get("SizeC"), d.get("SizeT")
    if c == 2 and t in (1, None):
        verdict.append("file declares two channels")
    elif t == 2:
        verdict.append("file declares two timepoints")
    if bf and "SizeC" in bf:
        if bf.get("SizeC") == 2 and bf.get("SizeT") == 1:
            verdict.append("Bio-Formats reads two channels")
        elif bf.get("SizeT") == 2:
            verdict.append("Bio-Formats reads two timepoints")
        if c is not None and bf.get("SizeC") != c:
            verdict.append("MISMATCH between declared and Bio-Formats SizeC")
        if tf["is_ome"] and bf.get("reader") and bf["reader"] != "OMETiffReader":
            verdict.append(f"Bio-Formats did not use its OME-TIFF reader ({bf['reader']}), so it ignored the OME-XML")
    print("Summary    ", "; ".join(verdict) if verdict else "no conclusion")
    print()
    return {"tifffile": tf, "bioformats": bf, "stats": st}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original")
    ap.add_argument("swapped", nargs="?")
    ap.add_argument("--showinf", help="path to Bio-Formats showinf (bftools)")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                    help="crop box used in the Fiji import, to compare pixels against the original")
    ap.add_argument("--full", action="store_true",
                    help="the swapped file covers the whole original (no crop in Fiji); compare everything")
    args = ap.parse_args()
    if args.crop and args.full:
        ap.error("use either --crop or --full, not both")
    crop = tuple(args.crop) if args.crop else (original_full_box(args.original) if args.full else None)

    report("ORIGINAL", args.original, args.showinf)
    if args.swapped:
        report("SWAPPED ", args.swapped, args.showinf)
        if crop:
            print("=" * 78)
            print("PIXEL COMPARISON (original region vs swapped file)")
            print("=" * 78)
            res = compare_to_original(args.original, args.swapped, crop)
            if "error" in res:
                print(res["error"])
            else:
                print(f"shape {res['shape']}")
                print(f"same order identical:    {res['same_order_equal']}  "
                      f"(max abs diff {res['same_order_max_abs_diff']})")
                if "swapped_order_equal" in res:
                    print(f"reversed order identical: {res['swapped_order_equal']}")
                if res["same_order_equal"]:
                    print("=> the swap relabelled the planes without changing the data")
                elif res.get("swapped_order_equal"):
                    print("=> the planes are the same but in reverse order")
                else:
                    print("=> not identical. Before concluding the data changed, check that the crop box "
                          "matches the one used in Fiji and that Fiji opened the full-resolution level.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
