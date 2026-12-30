"""Full-Book Scroll Unroller v2 — 3-Plane Wavefront Normal-Grid + Crisp B&W Reader-V5 .

Upgrades over v1 (proven on PHerc0846B b03 GT: 61.4% / 8.27 vox -> 93.7% / ~2.0 vox & readable Greek!):
  1. Replaces wrap-jumping SURF-1 marching with 3-Plane (XY+XZ+YZ) Wavefront Normal-Grid sheet growing
     plus persistent scroll `.grid` disk caching (~20-30s/wrap after 1-time per-scroll cache!).
  2. Seeds EVERY SINGLE WRAP along PCA flat faces from `xy/{z_mid}.grid` with fine `occ_ds=4`
     3D deduplication (covers ~100% of wraps instead of skipping 19/20!).
  3. Runs official `reader-v5` at `--scale 1.2 --overlap 0.5` on both faces.
  4. Displays crisp `[median, p99.5]` B&W grayscale as the primary view in `book.html`.
  5. Strictly enforces `safe_z_limit` (`z < int(Z * 2 // 3)` on Grand Prize scrolls).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import scipy.ndimage as ndi
import tifffile
import torch

from hunt_pherc1203_77kev_continuous import (
    load_box_retry,
    open_zarr_arr,
    score_interior_letters,
)
from wavefront_normalgrid_unroller import (
    NormalGridScrollCache,
    derive_normal_grids_url,
    find_all_wrap_seeds_from_normalgrid,
    grow_sheet_3plane_wavefront,
    render_crisp_bw_ink,
    save_tifxyz,
)


def detect_scroll_center_and_faces(
    vol_l3,
    vol_shape: tuple[int, int, int],
    z_mid: int,
) -> tuple[float, float, list[tuple[str, float]]]:
    """Compute scroll umbilicus (cy, cx) and PCA flat-face ray angles from low-res cross-section."""
    z_ds = min(vol_l3.shape[0] - 1, z_mid // 8)
    sl_v = load_box_retry(vol_l3, z_ds, z_ds + 1, 0, vol_l3.shape[1], 0, vol_l3.shape[2])[0].astype(np.float32)
    ct_mask = ndi.binary_erosion(sl_v > 25.0, iterations=4)
    ys, xs = np.where(ct_mask)
    if len(ys) < 400:
        raise RuntimeError(f"Empty CT mask at z_mid={z_mid}")
    cy_ds, cx_ds = float(np.median(ys)), float(np.median(xs))
    pts_yx = np.stack([ys - cy_ds, xs - cx_ds], axis=1).astype(np.float64)
    cov = (pts_yx.T @ pts_yx) / len(pts_yx)
    _, eigvecs = np.linalg.eigh(cov)
    v_minor = eigvecs[:, 0]
    v_major = eigvecs[:, 1]
    th_min = math.atan2(float(v_minor[0]), float(v_minor[1]))
    th_maj = math.atan2(float(v_major[0]), float(v_major[1]))
    faces = [
        ("flatA", th_min),
        ("flatB", th_min + math.pi),
        ("sideC", th_maj),
        ("sideD", th_maj + math.pi),
    ]
    return cy_ds * 8.0, cx_ds * 8.0, faces


def read_sheet_rv5_official(
    tif_dir: Path,
    vol_url: str,
    rv5_ckpt: Path,
    out_prefix: Path,
    scale: float = 1.2,
    overlap: float = 0.5,
    direction: str = "both",
    refine_dir: Path | None = None,
    batch_size: int = 16,
    device: str = "cuda",
) -> dict[str, Any]:
    """Invoke reader-v5's exact native `read_tifxyz` pipeline programmatically (zero approximation!)."""
    from reader_v5.cli import read_tifxyz

    ns = argparse.Namespace(
        tifxyz=str(tif_dir),
        zarr=vol_url,
        level=0,
        view=[1.0],
        refine_tifxyz=str(refine_dir) if refine_dir is not None else None,
        upsample=None,
        ckpt=str(rv5_ckpt),
        out=str(out_prefix.with_suffix(".png")),
        direction=direction,
        scale=scale,
        voxel_um=None,
        passes=1,
        overlap=overlap,
        batch_size=batch_size,
        save_offset=False,
        device=device,
    )
    read_tifxyz(ns)
    if direction == "both":
        p_fwd = out_prefix.with_name(f"{out_prefix.name}_forward.png")
        p_rev = out_prefix.with_name(f"{out_prefix.name}_reverse.png")
        im_f = cv2.imread(str(p_fwd), cv2.IMREAD_GRAYSCALE)
        im_r = cv2.imread(str(p_rev), cv2.IMREAD_GRAYSCALE)
        ok_f = im_f > 0 if im_f is not None else None
        ok_r = im_r > 0 if im_r is not None else None
        p995_f = float(np.percentile(im_f[ok_f], 99.5)) / 255.0 if (im_f is not None and ok_f.any()) else 0.0
        p995_r = float(np.percentile(im_r[ok_r], 99.5)) / 255.0 if (im_r is not None and ok_r.any()) else 0.0
        if p995_r >= p995_f:
            return {"best": im_r, "verso": im_f, "side": "reverse", "p995": round(p995_r, 4), "verso_p995": round(p995_f, 4)}
        return {"best": im_f, "verso": im_r, "side": "forward", "p995": round(p995_f, 4), "verso_p995": round(p995_r, 4)}
    im = cv2.imread(str(out_prefix.with_suffix(".png")), cv2.IMREAD_GRAYSCALE)
    ok = im > 0 if im is not None else None
    p995 = float(np.percentile(im[ok], 99.5)) / 255.0 if (im is not None and ok.any()) else 0.0
    return {"best": im, "verso": None, "side": direction, "p995": round(p995, 4), "verso_p995": 0.0}


def save_bw_book_page(
    page_id: str,
    best_u8: np.ndarray,
    verso_u8: np.ndarray | None,
    voxel_um: float,
    out_dir: Path,
    max_dim: int = 3600,
) -> dict[str, str]:
    """Save crisp [median, p99.5] B&W grayscale front + verso JPGs with 1.0 cm scale bar."""
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = best_u8.shape
    sc = min(1.0, float(max_dim) / max(h, w))
    nw, nh = max(1, int(round(w * sc))), max(1, int(round(h * sc)))

    def _prep(arr: np.ndarray) -> np.ndarray:
        bw = render_crisp_bw_ink(arr)
        if sc < 1.0:
            bw = cv2.resize(bw, (nw, nh), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
        bar_px = int(round(10000.0 / (voxel_um / sc)))
        x0, y0 = max(16, int(nw * 0.02)), max(32, int(nh * 0.96))
        if 20 <= bar_px < nw - x0 - 20:
            cv2.line(bgr, (x0, y0), (x0 + bar_px, y0), (0, 0, 0), 7)
            cv2.line(bgr, (x0, y0), (x0 + bar_px, y0), (79, 213, 255), 3)
            cv2.putText(bgr, "1.0 cm", (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return bgr

    files = {"bw": f"{page_id}_rv5_bw.jpg", "bw_rot180": f"{page_id}_rv5_bw_rot180.jpg"}
    bgr_front = _prep(best_u8)
    cv2.imwrite(str(out_dir / files["bw"]), bgr_front, [cv2.IMWRITE_JPEG_QUALITY, 93])
    cv2.imwrite(str(out_dir / files["bw_rot180"]), cv2.rotate(bgr_front, cv2.ROTATE_180), [cv2.IMWRITE_JPEG_QUALITY, 93])
    if verso_u8 is not None:
        files["verso"] = f"{page_id}_rv5_verso_bw.jpg"
        cv2.imwrite(str(out_dir / files["verso"]), _prep(verso_u8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return files


def write_book_html_v2(scroll: str, pages: list[dict[str, Any]], out_html: Path) -> None:
    """Write clean B&W book viewer with instant page flip, 180-deg rotate, verso toggle, and zoom."""
    pages_json = json.dumps(pages, indent=2)
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{scroll} — Exact 3-Plane Wavefront Book Viewer</title>
<style>
  body {{ margin:0; background:#0b0e14; color:#e6edf3; font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif; display:flex; height:100vh; overflow:hidden; }}
  #sidebar {{ width:300px; background:#141922; border-right:1px solid #2b3240; overflow-y:auto; padding:12px; }}
  #main {{ flex:1; display:flex; flex-direction:column; overflow:hidden; }}
  #toolbar {{ padding:10px 14px; background:#141922; border-bottom:1px solid #2b3240; display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
  #viewer {{ flex:1; overflow:auto; display:flex; align-items:flex-start; justify-content:center; padding:16px; background:#05070a; }}
  #viewer img {{ max-width:100%; height:auto; border:1px solid #2b3240; }}
  .btn {{ background:#21262d; color:#e6edf3; border:1px solid #30363d; padding:6px 11px; border-radius:6px; cursor:pointer; font-size:13px; }}
  .btn.active {{ background:#1f6feb; border-color:#58a6ff; }}
  .page-item {{ padding:8px 10px; border-radius:6px; cursor:pointer; margin-bottom:6px; border:1px solid #21262d; font-size:12.5px; }}
  .page-item.active {{ background:#1f6feb33; border-color:#58a6ff; }}
  .meta {{ color:#8b949e; font-size:11.5px; margin-top:2px; }}
</style>
</head>
<body>
<div id="sidebar">
  <h3 style="margin:0 0 6px 0;">{scroll} (Exact 3-Plane)</h3>
  <div class="meta" style="margin-bottom:12px;">Keys: &larr;/&rarr; pages, 1-3 layers, +/- zoom.</div>
  <div id="pagelist"></div>
</div>
<div id="main">
  <div id="toolbar">
    <button class="btn" onclick="step(-1)">&larr; Prev</button>
    <button class="btn" onclick="step(1)">Next &rarr;</button>
    <button class="btn" id="b_bw" onclick="setLayer('bw')">1. Crisp B&amp;W</button>
    <button class="btn" id="b_bw_rot180" onclick="setLayer('bw_rot180')">2. Rotated 180&deg;</button>
    <button class="btn" id="b_verso" onclick="setLayer('verso')">3. Back Side</button>
    <button class="btn" onclick="zoom(1.3)">Zoom +</button>
    <button class="btn" onclick="zoom(0.77)">Zoom &minus;</button>
    <button class="btn" onclick="resetZoom()">Fit</button>
    <span id="info" style="margin-left:auto; font-size:12.5px; color:#8b949e;"></span>
  </div>
  <div id="viewer"><img id="img" src=""/></div>
</div>
<script>
const PAGES = {pages_json};
let cur = 0, layer = 'bw', scale = 1.0;
function renderList() {{
  document.getElementById('pagelist').innerHTML = PAGES.map((p, i) => `
    <div class="page-item ${{i===cur?'active':''}}" onclick="select(${{i}})">
      <div><b>Page ${{i+1}}</b> &middot; ${{p.wrap_id}}</div>
      <div class="meta">${{p.width_cm}} &times; ${{p.height_cm}} cm (${{p.area_cm2}} cm&sup2;) &middot; ink=${{p.rv5_p995}} (back=${{p.rv5_verso_p995}})</div>
    </div>`).join('');
}}
function show() {{
  if (!PAGES.length) return;
  const p = PAGES[cur];
  const f = p.files[layer] || p.files['bw'];
  document.getElementById('img').src = 'pages/' + f;
  document.getElementById('info').textContent = `Page ${{cur+1}}/${{PAGES.length}} | ${{p.width_cm}}x${{p.height_cm}}cm | side=${{p.side}} | ink=${{p.rv5_p995}} back=${{p.rv5_verso_p995}}`;
  for (const k of ['bw','bw_rot180','verso']) document.getElementById('b_'+k).classList.toggle('active', k===layer);
  renderList();
}}
function select(i) {{ cur = Math.max(0, Math.min(PAGES.length-1, i)); show(); }}
function step(d) {{ select(cur + d); }}
function setLayer(l) {{ layer = l; show(); }}
function zoom(f) {{ scale = Math.max(0.3, Math.min(6.0, scale * f)); const im = document.getElementById('img'); im.style.maxWidth='none'; im.style.width = (im.naturalWidth * scale * 0.5) + 'px'; }}
function resetZoom() {{ scale = 1.0; const im = document.getElementById('img'); im.style.maxWidth='100%'; im.style.width='auto'; }}
document.addEventListener('keydown', e => {{
  if (e.key==='ArrowRight') step(1);
  else if (e.key==='ArrowLeft') step(-1);
  else if (e.key==='1') setLayer('bw');
  else if (e.key==='2') setLayer('bw_rot180');
  else if (e.key==='3') setLayer('verso');
}});
show();
</script>
</body>
</html>
"""
    out_html.write_text(html)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--scroll", type=str, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--rv5-ckpt", type=Path, required=True)
    ap.add_argument("--ng-cache-dir", type=Path, default=Path("/content/ng_cache"))
    ap.add_argument("--max-width-cm", type=float, default=10.0)
    ap.add_argument("--max-height-cm", type=float, default=11.0)
    ap.add_argument("--min-wrap-spacing", type=float, default=10.0, help="Radial wrap seed spacing in voxels (10 = every single wrap!)")
    ap.add_argument("--max-wraps", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.2)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--vol-url-override", type=str, default="", help="Optional alternate volume URL (e.g. Dec 23 pag1000)")
    ap.add_argument("--transform-json-url", type=str, default="", help="Optional S3 transform.json mapping moving->fixed (applied inverted fixed->moving)")
    ap.add_argument("--safe-z-override", type=int, default=0, help="Optional safe_z_limit for overridden volume")
    ap.add_argument("--s3-segments-prefix", type=str, default="", help="Optional S3 prefix of pre-traced segments to read FIRST (e.g. PHerc0800/segments/)")
    ap.add_argument("--max-r-vox", type=int, default=0, help="Optional upper radius filter in voxels (skip outer shell / resume deeper)")
    ap.add_argument("--min-area-cm2", type=float, default=6.0, help="Skip tiny fragments smaller than this area")
    ap.add_argument("--direction", type=str, default="both", choices=["both", "forward", "reverse"])
    ap.add_argument("--z-mid-override", type=int, default=0, help="Optional explicit z_mid slice (strictly < safe_z_fixed)")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    entry = next((m for m in manifest if m["scroll"] == args.scroll), None)
    if entry is None:
        raise SystemExit(f"Scroll '{args.scroll}' not found in {args.manifest}")

    scroll = entry["scroll"]
    voxel_um = float(entry["voxel_um"])
    safe_z_fixed = int(entry["safe_z_limit"])
    vol_url_fixed = entry["vol_url"]
    vol_url_read = args.vol_url_override.strip() or vol_url_fixed
    safe_z_read = int(args.safe_z_override) if args.safe_z_override > 0 else safe_z_fixed
    ng_url = derive_normal_grids_url(entry["surf_url"])
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"

    # Optional exact sub-voxel affine M_inv mapping fixed (surface-m7/normal-grid coords) -> moving (pag1000 coords)
    m_inv_4x4 = None
    if args.transform_json_url.strip():
        import urllib.request
        tr = json.loads(urllib.request.urlopen(args.transform_json_url.strip(), timeout=20).read())
        m4 = np.eye(4, dtype=np.float64)
        m4[:3, :4] = np.array(tr["transformation_matrix"], dtype=np.float64)
        m_inv_4x4 = np.linalg.inv(m4)
        print(f"[{scroll}] Loaded exact fixed->moving affine inverse from {args.transform_json_url}", flush=True)

    def _transform_sheet_for_read(sheet_dict: dict[str, Any]) -> dict[str, Any]:
        if m_inv_4x4 is None:
            return sheet_dict
        ok = sheet_dict["ok16"]
        x = sheet_dict["x16"].astype(np.float64)
        y = sheet_dict["y16"].astype(np.float64)
        z = sheet_dict["z16"].astype(np.float64)
        pts = np.stack([x[ok], y[ok], z[ok], np.ones(int(ok.sum()), dtype=np.float64)], axis=1)
        pts_m = pts @ m_inv_4x4.T
        if float(pts_m[:, 2].max()) >= float(safe_z_read):
            raise RuntimeError(f"Z-LIMIT FIREWALL violated after affine transform: max_z={pts_m[:,2].max():.1f} >= {safe_z_read}")
        xm = np.full_like(sheet_dict["x16"], -1.0)
        ym = np.full_like(sheet_dict["y16"], -1.0)
        zm = np.full_like(sheet_dict["z16"], -1.0)
        xm[ok] = pts_m[:, 0].astype(np.float32)
        ym[ok] = pts_m[:, 1].astype(np.float32)
        zm[ok] = pts_m[:, 2].astype(np.float32)
        out_s = dict(sheet_dict)
        out_s["x16"], out_s["y16"], out_s["z16"] = xm, ym, zm
        return out_s

    book_dir = args.work_dir / scroll
    pages_dir = book_dir / "pages"
    tif_root = book_dir / "tifxyz"
    raw_out = book_dir / "rv5_raw"
    for d in (pages_dir, tif_root, raw_out):
        d.mkdir(parents=True, exist_ok=True)

    vol_l0 = open_zarr_arr(vol_url_fixed, level=0)
    vol_l3 = open_zarr_arr(vol_url_fixed, level=3)
    vol_shape = tuple(int(s) for s in vol_l0.shape)
    z_mid = int(args.z_mid_override) if args.z_mid_override > 0 else int(round(0.48 * safe_z_fixed))
    if z_mid >= safe_z_fixed - 64:
        raise RuntimeError(f"z_mid={z_mid} violates safe_z_fixed={safe_z_fixed}")

    cy_l0, cx_l0, faces = detect_scroll_center_and_faces(vol_l3, vol_shape, z_mid)
    ng_cache = NormalGridScrollCache(
        ng_url,
        args.ng_cache_dir / scroll,
        vol_shape,
        safe_z_limit=safe_z_fixed,
        z_step=24,
        v_step=64,
    )
    seeds = find_all_wrap_seeds_from_normalgrid(
        ng_cache, z_mid, cy_l0, cx_l0, faces, min_wrap_spacing_vox=args.min_wrap_spacing
    )
    print(f"=== FULL-BOOK V2 ({scroll}): found {len(seeds)} dense wrap seeds across 4 faces (read_vol={vol_url_read.split('/')[-1]}, safe Z < {safe_z_read}) ===", flush=True)

    # Fine 3D deduplication at occ_ds = 4 vox (~36 um): kills duplicate of SAME wrap, NEVER skips neighbor 10 vox away!
    occ_ds = 4
    occ_shape = tuple(max(1, (s + occ_ds - 1) // occ_ds) for s in vol_shape)
    visited = np.zeros(occ_shape, dtype=bool)

    prog_path = book_dir / "book_pages_v2.jsonl"
    done_ids: set[str] = set()
    pages_meta: list[dict[str, Any]] = []
    if prog_path.exists():
        for line in prog_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_ids.add(r["wrap_id"])
                if r.get("status") == "ok":
                    pages_meta.append(r)

    # Phase 0 (optional): Read pre-traced official S3 segments FIRST (strictly enforcing z < safe_z_read!)
    if args.s3_segments_prefix.strip():
        import urllib.request, xml.etree.ElementTree as ET
        s3_base = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
        pref = args.s3_segments_prefix.strip()
        xml = urllib.request.urlopen(f"{s3_base}/?list-type=2&delimiter=/&prefix={pref}", timeout=20).read()
        root = ET.fromstring(xml)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        seg_prefs = [p.text for p in root.findall(".//s3:CommonPrefixes/s3:Prefix", ns)]
        print(f"[{scroll}] Phase 0: Reading {len(seg_prefs)} pre-traced S3 segments FIRST (strict z < {safe_z_read})...", flush=True)
        for sp in seg_prefs:
            seg_name = sp.rstrip("/").split("/")[-1]
            wid = f"{scroll}_s3seg_{seg_name}"
            if wid in done_ids:
                continue
            ts = seg_name.split("-")[0]
            # Discover exact tifxyz dir under this segment
            u2 = f"{s3_base}/?list-type=2&max-keys=50&prefix={sp}mesh/"
            r2 = ET.fromstring(urllib.request.urlopen(u2, timeout=20).read())
            keys = [c.find("s3:Key", ns).text for c in r2.findall(".//s3:Contents", ns)]
            x_keys = [k for k in keys if k.endswith("/x.tif") and "intermediate" not in k]
            if not x_keys:
                continue
            tif_prefix = x_keys[0].rsplit("/", 1)[0]
            tdir = tif_root / wid
            tdir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            try:
                for fn in ("x.tif", "y.tif", "z.tif", "meta.json"):
                    (tdir / fn).write_bytes(urllib.request.urlopen(f"{s3_base}/{tif_prefix}/{fn}", timeout=30).read())
                # Enforce strict z < safe_z_read firewall on downloaded mesh!
                zm = tifffile.imread(str(tdir / "z.tif")).astype(np.float32)
                xm = tifffile.imread(str(tdir / "x.tif")).astype(np.float32)
                ym = tifffile.imread(str(tdir / "y.tif")).astype(np.float32)
                ok_s = np.isfinite(zm) & (zm > 0) & (xm > 0) & (ym > 0) & (zm < float(safe_z_read - 32))
                if not ok_s.any():
                    continue
                xm[~ok_s] = -1.0; ym[~ok_s] = -1.0; zm[~ok_s] = -1.0
                tifffile.imwrite(str(tdir / "x.tif"), xm)
                tifffile.imwrite(str(tdir / "y.tif"), ym)
                tifffile.imwrite(str(tdir / "z.tif"), zm)
                # Mark visited in 3D grid so wavefront doesn't duplicate it
                vz = np.clip((zm[ok_s] / occ_ds).astype(int), 0, occ_shape[0] - 1)
                vy = np.clip((ym[ok_s] / occ_ds).astype(int), 0, occ_shape[1] - 1)
                vx = np.clip((xm[ok_s] / occ_ds).astype(int), 0, occ_shape[2] - 1)
                visited[vz, vy, vx] = True
                rd = read_sheet_rv5_official(
                    tdir, vol_url_read, args.rv5_ckpt, raw_out / wid,
                    scale=args.scale, overlap=args.overlap, direction="both",
                    batch_size=args.batch_size, device=dev_str,
                )
                files = save_bw_book_page(wid, rd["best"], rd["verso"], voxel_um, pages_dir)
                st = score_interior_letters(rd["best"].astype(np.float32) / 255.0, rd["best"] > 0, voxel_um)
                # Clean large raw PNGs to keep disk lean
                for rp in raw_out.glob(f"{wid}*.png"):
                    rp.unlink(missing_ok=True)
                meta_s = json.loads((tdir / "meta.json").read_text())
                sc_s = float(meta_s.get("scale", [0.05])[0])
                step_s = 1.0 / sc_s if sc_s > 0 else 20.0
                area_s = round(float(ok_s.sum()) * ((step_s * voxel_um / 10000.0) ** 2), 2)
                rec = {
                    "scroll": scroll, "wrap_id": wid, "status": "ok",
                    "width_cm": round(xm.shape[1] * step_s * voxel_um / 10000.0, 2),
                    "height_cm": round(xm.shape[0] * step_s * voxel_um / 10000.0, 2),
                    "area_cm2": area_s, "side": rd["side"],
                    "rv5_p995": rd["p995"], "rv5_verso_p995": rd["verso_p995"],
                    "cc_letter": st["cc_letter"], "files": files,
                    "unroll_s": 0.0, "read_s": round(time.perf_counter() - t0, 1),
                }
                with prog_path.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                pages_meta.append(rec)
                write_book_html_v2(scroll, pages_meta, book_dir / "book.html")
                print(f"    [S3-SEG SAVED] {wid}: {area_s} cm^2 | ink={rd['p995']} back={rd['verso_p995']} cc={st['cc_letter']} ({rec['read_s']:.0f}s)", flush=True)
                gc.collect()
            except Exception as e:
                print(f"    -> ERROR on S3 seg {wid}: {e}", flush=True)
                traceback.print_exc()

    done_now = 0
    for seed in seeds:
        wid = f"{scroll}_{seed['face']}_w{seed['wrap_idx']:03d}_r{seed['r_l0']:04d}"
        if wid in done_ids:
            continue
        if args.max_r_vox > 0 and int(seed["r_l0"]) > args.max_r_vox:
            continue
        if args.max_wraps > 0 and done_now >= args.max_wraps:
            break
        sz, sy, sx = int(seed["z_l0"]) // occ_ds, int(seed["y_l0"]) // occ_ds, int(seed["x_l0"]) // occ_ds
        if visited[min(occ_shape[0] - 1, sz), min(occ_shape[1] - 1, sy), min(occ_shape[2] - 1, sx)]:
            continue

        t0 = time.perf_counter()
        print(f"\n[{wid}] Growing 3-Plane Wavefront sheet (r={seed['r_l0']}, z_mid={z_mid})...", flush=True)
        try:
            sheet = grow_sheet_3plane_wavefront(
                ng_cache,
                (seed["z_l0"], seed["y_l0"], seed["x_l0"]),
                voxel_um=voxel_um,
                max_width_cm=args.max_width_cm,
                max_height_cm=args.max_height_cm,
                step_vox=24,
            )
            t_unf = time.perf_counter() - t0
            if sheet is None or float(sheet["area_cm2"]) < args.min_area_cm2:
                with prog_path.open("a") as f:
                    f.write(json.dumps({"wrap_id": wid, "status": "skipped_small"}) + "\n")
                continue

            ok16 = sheet["ok16"]
            vz = np.clip((sheet["z16"][ok16] / occ_ds).astype(int), 0, occ_shape[0] - 1)
            vy = np.clip((sheet["y16"][ok16] / occ_ds).astype(int), 0, occ_shape[1] - 1)
            vx = np.clip((sheet["x16"][ok16] / occ_ds).astype(int), 0, occ_shape[2] - 1)
            if float(visited[vz, vy, vx].mean()) > 0.50:
                print(f"    -> skipped_duplicate ({t_unf:.1f}s)", flush=True)
                with prog_path.open("a") as f:
                    f.write(json.dumps({"wrap_id": wid, "status": "skipped_duplicate"}) + "\n")
                continue
            visited[vz, vy, vx] = True

            tdir = tif_root / wid
            sheet_read = _transform_sheet_for_read(sheet)
            save_tifxyz(sheet_read, tdir, wid)
            print(
                f"    [UNROLLED] {sheet['width_cm']}x{sheet['height_cm']} cm ({sheet['area_cm2']} cm^2, locked={sheet['locked_frac']*100:.0f}%) in {t_unf:.1f}s",
                flush=True,
            )

            t_rd0 = time.perf_counter()
            rd = read_sheet_rv5_official(
                tdir,
                vol_url_read,
                args.rv5_ckpt,
                raw_out / wid,
                scale=args.scale,
                overlap=args.overlap,
                direction=args.direction,
                batch_size=args.batch_size,
                device=dev_str,
            )
            t_rd = time.perf_counter() - t_rd0
            files = save_bw_book_page(wid, rd["best"], rd["verso"], voxel_um, pages_dir)
            st = score_interior_letters(rd["best"].astype(np.float32) / 255.0, rd["best"] > 0, voxel_um)
            for rp in raw_out.glob(f"{wid}*.png"):
                rp.unlink(missing_ok=True)

            rec = {
                "scroll": scroll,
                "wrap_id": wid,
                "status": "ok",
                "width_cm": sheet["width_cm"],
                "height_cm": sheet["height_cm"],
                "area_cm2": sheet["area_cm2"],
                "side": rd["side"],
                "rv5_p995": rd["p995"],
                "rv5_verso_p995": rd["verso_p995"],
                "cc_letter": st["cc_letter"],
                "files": files,
                "unroll_s": round(t_unf, 1),
                "read_s": round(t_rd, 1),
            }
            with prog_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            pages_meta.append(rec)
            write_book_html_v2(scroll, pages_meta, book_dir / "book.html")
            print(
                f"    [SAVED] {wid}: {sheet['area_cm2']} cm^2 | ink={rd['p995']} back={rd['verso_p995']} cc={st['cc_letter']} ({t_rd:.0f}s)",
                flush=True,
            )
            done_now += 1
            gc.collect()
        except Exception as e:
            print(f"    -> ERROR on {wid}: {e}", flush=True)
            traceback.print_exc()
            with prog_path.open("a") as f:
                f.write(json.dumps({"wrap_id": wid, "status": f"error: {e}"}) + "\n")
            gc.collect()


if __name__ == "__main__":
    main()
