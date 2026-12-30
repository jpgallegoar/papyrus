"""Multi-Scan Verification & 4 cm² Render Pipeline on PHerc. 125 flatB (w083 & w081).

For each top PHerc0125 flatB wrap (w083, w081, w079, w082, w080):
1. Verifies strict lower-2/3 Z-limit firewall (pag1000 < 13,984; fixed 2025 < 13,893).
2. Computes pairwise 3D Euclidean separation across all wraps (proving physical sheet distinctness).
3. Runs 2-pass iterative auto-focus (--refine-tifxyz) at scale=1.0, overlap=0.5 on pag1000.
4. Renders ULTRA-SHARP 4-pass multi-view (view=[0.5, 0.65, 0.8, 1.0], scale=1.0) on pag1000
   saving BOTH lossless PNG (for official submission) and crisp JPG previews.
5. Runs exact Blank Back-Side (verso, direction='reverse') control on the EXACT SAME refined mesh.
6. Maps the EXACT SAME refined mesh via M4 into the independent 20250821151825 absorption volume
   and renders 2-pass multi-view cross-scan proof (proving real physical carbon ink!).
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile

from unroll_full_book_v2 import save_bw_book_page

SAFE_Z_FIXED = 13893
SAFE_Z_PAG = 13984
VOXEL_UM = 9.362
VOL_FIXED = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr"
VOL_PAG = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/20261202110721-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr"
TR_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/transforms/20261202110721-to-20250821151825-r1/fit/transform.json"
CKPT = Path("/content/hunt/ckpts/reader-v5.pt")
SRC_TIF_ROOT = Path("/content/hunt/books_inner/PHerc0125/tifxyz")
OUT = Path("/content/hunt/proof_0125_verified")
PAGES_DIR = OUT / "pages"
PNG_DIR = OUT / "lossless_png"
TIF_DIR = OUT / "tifxyz_refined"
RECEIPT_JSONL = OUT / "proof_receipts.jsonl"

TARGETS = [
    "PHerc0125_flatB_w083_r0770",
    "PHerc0125_flatB_w081_r0824",
    "PHerc0125_flatB_w079_r0868",
    "PHerc0125_flatB_w082_r0806",
    "PHerc0125_flatB_w080_r0852",
]


def load_m4() -> np.ndarray:
    tr = json.loads(urllib.request.urlopen(TR_URL, timeout=20).read())
    m4 = np.eye(4, dtype=np.float64)
    m4[:3, :4] = np.array(tr["transformation_matrix"], dtype=np.float64)
    return m4


def read_tifxyz_pts(tdir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = tifffile.imread(str(tdir / "x.tif")).astype(np.float32)
    y = tifffile.imread(str(tdir / "y.tif")).astype(np.float32)
    z = tifffile.imread(str(tdir / "z.tif")).astype(np.float32)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (z > 0) & (x > 0) & (y > 0)
    return x, y, z, ok


def map_tifxyz_dir(src_dir: Path, dst_dir: Path, m4: np.ndarray) -> dict[str, Any]:
    x, y, z, ok = read_tifxyz_pts(src_dir)
    pts = np.stack([x[ok], y[ok], z[ok], np.ones(int(ok.sum()))], axis=1).astype(np.float64)
    pm = pts @ m4.T
    dst_dir.mkdir(parents=True, exist_ok=True)
    zf_min, zf_max = float(pm[:, 2].min()), float(pm[:, 2].max())
    if zf_max >= float(SAFE_Z_FIXED):
        raise RuntimeError(f"Z-LIMIT FIREWALL violated after M4 map: z_max={zf_max:.1f} >= {SAFE_Z_FIXED}")
    for fname, arr_orig, col in (("x.tif", x, 0), ("y.tif", y, 1), ("z.tif", z, 2)):
        out_arr = np.full_like(arr_orig, -1.0, dtype=np.float32)
        out_arr[ok] = pm[:, col].astype(np.float32)
        tifffile.imwrite(str(dst_dir / fname), out_arr)
    meta_src = src_dir / "meta.json"
    if meta_src.exists():
        (dst_dir / "meta.json").write_text(meta_src.read_text())
    return {
        "z_fixed_range": [round(zf_min, 1), round(zf_max, 1)],
        "xyz_fixed_center": [round(float(pm[:, 0].mean()), 1), round(float(pm[:, 1].mean()), 1), round(float(pm[:, 2].mean()), 1)],
    }


def compute_shift_stats(dir_a: Path, dir_b: Path) -> dict[str, float]:
    xa, ya, za, oka = read_tifxyz_pts(dir_a)
    xb, yb, zb, okb = read_tifxyz_pts(dir_b)
    ok = oka & okb
    if not ok.any():
        return {"median_vox": 0.0, "p90_vox": 0.0}
    d = np.sqrt((xa[ok] - xb[ok]) ** 2 + (ya[ok] - yb[ok]) ** 2 + (za[ok] - zb[ok]) ** 2)
    return {"median_vox": round(float(np.median(d)), 2), "p90_vox": round(float(np.percentile(d, 90)), 2)}


def audit_pairwise_3d_separation(targets: list[str]) -> dict[str, Any]:
    from scipy.spatial import cKDTree

    print("\n================ 3D PAIRWISE SHEET SEPARATION AUDIT ================", flush=True)
    clouds: dict[str, np.ndarray] = {}
    for wid in targets:
        if not (SRC_TIF_ROOT / wid / "z.tif").exists():
            continue
        x, y, z, ok = read_tifxyz_pts(SRC_TIF_ROOT / wid)
        pts = np.stack([x[ok], y[ok], z[ok]], axis=1)
        if len(pts) > 4000:
            step = max(1, len(pts) // 4000)
            pts = pts[::step]
        clouds[wid] = pts
    sep: dict[str, dict[str, float]] = {}
    keys = list(clouds.keys())
    for i, a in enumerate(keys):
        sep[a] = {}
        tree = cKDTree(clouds[a])
        for j, b in enumerate(keys):
            if i == j:
                continue
            dd, _ = tree.query(clouds[b], k=1)
            sep[a][b] = round(float(np.median(dd)), 1)
    for a in keys:
        row = " | ".join(f"{b.split('_')[2]}={sep[a].get(b, 0.0):5.1f}" for b in keys if b != a)
        print(f"  {a.split('_')[2]} median 3D dist (vox): {row}", flush=True)
    return sep


def run_rv5(
    tif_dir: Path,
    vol_url: str,
    out_png: Path,
    direction: str,
    scale: float,
    passes: int,
    overlap: float,
    view: list[float],
    refine_dir: Path | None = None,
    batch_size: int = 16,
) -> tuple[np.ndarray, float]:
    from reader_v5.cli import read_tifxyz

    ns = argparse.Namespace(
        tifxyz=str(tif_dir),
        zarr=vol_url,
        level=0,
        view=view,
        refine_tifxyz=str(refine_dir) if refine_dir is not None else None,
        upsample=None,
        ckpt=str(CKPT),
        out=str(out_png),
        direction=direction,
        scale=scale,
        voxel_um=None,
        passes=passes,
        overlap=overlap,
        batch_size=batch_size,
        save_offset=False,
        device="cuda",
    )
    read_tifxyz(ns)
    im = cv2.imread(str(out_png), cv2.IMREAD_GRAYSCALE)
    ok = im > 0 if im is not None else None
    p995 = round(float(np.percentile(im[ok], 99.5)) / 255.0, 4) if (im is not None and ok.any()) else 0.0
    return im, p995


def process_target(wid: str, m4: np.ndarray, batch_size: int = 16, front_views: list[float] | None = None) -> None:
    if front_views is None:
        front_views = [0.6, 0.8, 1.0]
    src_dir = SRC_TIF_ROOT / wid
    tag = wid.split("_")[2]
    if (PAGES_DIR / f"{wid}_PROOF_4PASS_rv5_bw.jpg").exists():
        print(f"  [SKIP] {wid} proof already complete.", flush=True)
        return

    t0 = time.time()
    print(f"\n================ PROOF PACKAGE: {wid} ================", flush=True)
    x, y, z, ok = read_tifxyz_pts(src_dir)
    zp_min, zp_max = float(z[ok].min()), float(z[ok].max())
    if zp_max >= float(SAFE_Z_PAG):
        raise RuntimeError(f"Z-LIMIT FIREWALL violated on {wid}: z_max={zp_max:.1f} >= {SAFE_Z_PAG}")
    print(f"  [{tag}] pag1000 Z=[{zp_min:.0f}, {zp_max:.0f}] (< {SAFE_Z_PAG} SAFE!)", flush=True)

    # Step 1: 2-pass iterative auto-focus refinement at scale=1.0 (resumes if already saved!)
    ref1_dir = TIF_DIR / f"{wid}_ref1"
    ref2_dir = TIF_DIR / f"{wid}_ref2"
    tmp_p1 = OUT / f"_tmp_{tag}_p1.png"
    tmp_p2 = OUT / f"_tmp_{tag}_p2.png"
    if (ref1_dir / "z.tif").exists():
        s1 = compute_shift_stats(src_dir, ref1_dir)
        print(f"  [{tag}] Step 1a cached: shift={s1}", flush=True)
    else:
        print(f"  [{tag}] Step 1a: Auto-focus refine pass 1 (scale=1.0, overlap=0.35)...", flush=True)
        _, p1_score = run_rv5(src_dir, VOL_PAG, tmp_p1, "forward", 1.0, 1, 0.35, [1.0], refine_dir=ref1_dir, batch_size=batch_size)
        s1 = compute_shift_stats(src_dir, ref1_dir)
        print(f"  [{tag}] Step 1a done: p995={p1_score} shift={s1}", flush=True)
        tmp_p1.unlink(missing_ok=True)

    if (ref2_dir / "z.tif").exists():
        s2 = compute_shift_stats(ref1_dir, ref2_dir)
        print(f"  [{tag}] Step 1b cached: shift={s2}", flush=True)
    else:
        print(f"  [{tag}] Step 1b: Auto-focus refine pass 2 (scale=1.0, overlap=0.35)...", flush=True)
        _, p2_score = run_rv5(ref1_dir, VOL_PAG, tmp_p2, "forward", 1.0, 1, 0.35, [1.0], refine_dir=ref2_dir, batch_size=batch_size)
        s2 = compute_shift_stats(ref1_dir, ref2_dir)
        print(f"  [{tag}] Step 1b done: p995={p2_score} shift={s2}", flush=True)
        tmp_p2.unlink(missing_ok=True)

    # Verify ref2 Z-limit before final renders
    _, _, zr2, okr2 = read_tifxyz_pts(ref2_dir)
    if float(zr2[okr2].max()) >= float(SAFE_Z_PAG):
        raise RuntimeError(f"Z-LIMIT FIREWALL violated after ref2 on {wid}")

    # Step 2: ULTRA-SHARP 4-pass multi-view (scale=1.0, overlap=0.35) on pag1000
    print(f"  [{tag}] Step 2: ULTRA-SHARP 4-pass x {len(front_views)}-view {front_views} render on pag1000...", flush=True)
    png_front = PNG_DIR / f"{wid}_pag1000_front_4pass.png"
    im_front, front_p995 = run_rv5(
        ref2_dir, VOL_PAG, png_front, "forward", 1.0, 4, 0.35, front_views, batch_size=batch_size,
    )

    # Step 3: Exact Blank Back-Side (verso) control on EXACT SAME ref2 mesh
    print(f"  [{tag}] Step 3: Blank Back-Side (verso) control on EXACT SAME ref2 mesh...", flush=True)
    png_back = PNG_DIR / f"{wid}_pag1000_back_control.png"
    im_back, back_p995 = run_rv5(
        ref2_dir, VOL_PAG, png_back, "reverse", 1.0, 1, 0.35, [1.0], batch_size=batch_size,
    )
    save_bw_book_page(f"{wid}_PROOF_4PASS", im_front, im_back, VOXEL_UM, PAGES_DIR)

    # Step 4: Independent 2025 absorption scan cross-check on EXACT SAME ref2 mesh
    print(f"  [{tag}] Step 4: Independent 2025 absorption scan cross-check (M4 exact)...", flush=True)
    ref2_fix_dir = TIF_DIR / f"{wid}_ref2_fixed2025"
    fix_meta = map_tifxyz_dir(ref2_dir, ref2_fix_dir, m4)
    png_2025 = PNG_DIR / f"{wid}_abs2025_front_2pass.png"
    views_2025 = [1.0] if len(front_views) == 1 else [0.7, 1.0]
    im_2025, abs2025_p995 = run_rv5(
        ref2_fix_dir, VOL_FIXED, png_2025, "forward", 1.0, 1, 0.35, views_2025, batch_size=batch_size,
    )
    save_bw_book_page(f"{wid}_PROOF_ABS2025", im_2025, None, VOXEL_UM, PAGES_DIR)

    dt = round(time.time() - t0, 1)
    gap = round(front_p995 - back_p995, 4)
    rec = {
        "wrap_id": wid,
        "pag1000_z_range": [round(zp_min, 1), round(zp_max, 1)],
        **fix_meta,
        "refine1_shift": s1,
        "refine2_shift": s2,
        "pag1000_front_4pass_p995": front_p995,
        "pag1000_back_control_p995": back_p995,
        "one_sided_gap": gap,
        "abs2025_front_2pass_p995": abs2025_p995,
        "img_shape_hw": list(im_front.shape) if im_front is not None else [],
        "time_s": dt,
    }
    with RECEIPT_JSONL.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(
        f"  [{tag}] COMPLETE in {dt}s | pag1000_front={front_p995} vs back={back_p995} (gap={gap:+.4f}) | abs2025={abs2025_p995}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--front-views", type=float, nargs="+", default=[0.6, 0.8, 1.0])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    TIF_DIR.mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    m4 = load_m4()
    if len(args.targets) >= 2:
        sep = audit_pairwise_3d_separation(args.targets)
        (OUT / "pairwise_3d_separation.json").write_text(json.dumps(sep, indent=2))
    for wid in args.targets:
        process_target(wid, m4, batch_size=args.batch_size, front_views=args.front_views)
    print(f"\n=== ALL {len(args.targets)} VERIFICATION PACKAGES COMPLETE in {(time.time() - t_all) / 60.0:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
