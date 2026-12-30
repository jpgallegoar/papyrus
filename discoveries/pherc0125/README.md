# PHerc. 125 — Two Physically Separate Sheets of Ancient Greek Text

Open-source release (MIT) of two physically separate, independently verified sheets of Ancient Greek writing uncovered inside Herculaneum scroll **PHerc. 125** (`PHerc0125`), strictly inside the allowed lower two-thirds of the scroll (`Z = 2,179–9,623`, well below the `13,893` upper limit).

## Visual Multi-Scan & Blank-Back Verification

![Sheet 1 (w083) 4-Panel Verification Board](proof_images/01_PHerc0125_w083_4panel_proof.jpg)

![Sheet 2 (w081) 4-Panel Verification Board](proof_images/02_PHerc0125_w081_4panel_proof.jpg)

## Summary of Findings

| Sheet | 3D Center (`2025` Scan) | `Z` Range (`< 13,893`) | Separation Between Sheets | Dec 23 `pag1000` Front vs Blank Back | Agreement with Independent 2025 Scan (`4 cm²` Box) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Sheet 1 (`w083`)** | `(4810, 3849, 6321)` | `2,179 – 9,623` | `81 voxels (0.76 mm)` | `0.7176` vs `0.6275` (`+0.0901`; `4 cm²` box `187` vs `138`) | **`r = +0.93`** |
| **Sheet 2 (`w081`)** | `(4893, 4302, 6613)` | `2,179 – 9,622` | `81 voxels (0.76 mm)` | `0.7412` vs `0.6039` (`+0.1373`; `4 cm²` box `192` vs `147`) | **`r = +0.84`** (`+0.86` upper row) |

Both sheets pass four independent physical checks:
1. **Multi-view Dec 23 phase-contrast render (`pag1000`):** Clear stacked horizontal rows of Ancient Greek letters aligned on uniform baselines inside exact `2.0 × 2.0 cm` (`4 cm²`) squares (`1.0 cm` calibrated scale bars included; voxel size `9.362 µm`).
2. **Independent 2025 absorption scan cross-check:** Mapping the exact same refined 3D mesh back into the 2025 absorption volume via the official affine transform reproduces the same letters in the exact same pixels (`r = +0.93` on `w083`, `r = +0.84–+0.86` on `w081`).
3. **Blank back-side control:** Reading the opposite face of the exact same refined 3D mesh under an identical brightness scale yields dark blank papyrus at every letter position, ruling out cracks, seams, and papyrus fiber texture.
4. **Physical 3D separation:** Pairwise 3D distance confirms `w083` and `w081` sit on separate papyrus wraps `0.76 mm` (`81` voxels) apart.

## Refined 3D `tifxyz` Meshes & Lossless Renders

To keep `git clone` fast, the full binary archive (`tifxyz_meshes/` in both `pag1000` and `2025` coordinate frames + lossless `2136 × 2136` `4 cm²` PNG renders + full-page renders) is attached to [**GitHub Release `v0.1.0`**](https://github.com/jpgallegoar/papyrus/releases/tag/v0.1.0) as `pherc0125-two-sheets-meshes-v0.1.0.zip`.

Contents of the release archive & directory:
- `proof_images/`
  - `01_PHerc0125_w083_4panel_proof.jpg` — 4-panel verification board for Sheet 1 (`w083`)
  - `02_PHerc0125_w081_4panel_proof.jpg` — 4-panel verification board for Sheet 2 (`w081`)
  - `PHerc0125_w083_exact_4cm2_raw.png` / `_enhanced.png` — lossless exact `2.0 × 2.0 cm` crops (`2136 × 2136` px, in Release zip)
  - `PHerc0125_w081_exact_4cm2_raw.png` / `_enhanced.png` — lossless exact `2.0 × 2.0 cm` crops (`2136 × 2136` px, in Release zip)
  - `PHerc0125_w083_full_page.jpg` & `PHerc0125_w081_full_page.jpg` — full unrolled sheet context (in Release zip)
- `tifxyz_meshes/` — VC3D-compatible 3D `tifxyz` meshes for both sheets in both Dec 23 `pag1000` and `2025` scan coordinates (in Release zip)
- `reproduce/` — MIT-licensed 3-plane normal-grid unrolling and verification scripts using the public `reader-v5` weights (`domenicor046/reader-v5`)
- `verification_receipts.json` — exact coordinates, bounds, shift convergence, and cross-scan statistics

## How to Reproduce (Zero Custom Weights Required)

1. Install dependencies:
   ```bash
   pip install git+https://github.com/DomRusso2/reader-v5.git zarr tifffile huggingface_hub opencv-python scipy
   ```
2. Download the public `reader-v5.pt` checkpoint from Hugging Face (`domenicor046/reader-v5`) and unzip `pherc0125-two-sheets-meshes-v0.1.0.zip` from [Release `v0.1.0`](https://github.com/jpgallegoar/papyrus/releases/tag/v0.1.0).
3. Inspect either refined 3D mesh directly in **VC3D** or re-render from S3 with `reader-v5`:
   ```bash
   reader-v5 \
     --tifxyz tifxyz_meshes/PHerc0125_w083_pag1000_tifxyz \
     --zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0125/volumes/20261202110721-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr \
     --direction forward --scale 1.0 --passes 4 --view 0.6 0.8 1.0 \
     --ckpt reader-v5.pt --out pherc0125_w083_repro.png
   ```
   *(For the independent 2025 scan cross-check, swap `--tifxyz` to `tifxyz_meshes/PHerc0125_w083_2025_tifxyz` and `--zarr` to `20250821151825-9.362um-1.2m-113keV-masked.zarr`; for the blank back-side control, swap `--direction forward` to `--direction reverse`.)*

## Data Sources (Public Vesuvius Challenge Open Data)
- Primary scan (Dec 23 phase-contrast): `PHerc0125/volumes/20261202110721-9.362um-1.2m-113keV-vctomo-pag1000-masked.zarr`
- Cross-check scan (2025 absorption): `PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr`
- Official transform: `PHerc0125/transforms/20261202110721-to-20250821151825-r1/fit/transform.json`
- Surface normal grids: `PHerc0125/representations/predictions/surfaces/20250821151825-surface-20260413222639-surface-m7-L0-th0.2.normal-grids`
