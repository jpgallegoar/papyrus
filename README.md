# Papyrus

Open-source tools, 3D surface meshes, and verified discoveries for reading carbonized Herculaneum scrolls in the [Vesuvius Challenge](https://scrollprize.org/).

## Contents

1. [**`discoveries/pherc0125/` — PHerc. 125: Two Physically Separate Sheets of Ancient Greek Text**](discoveries/pherc0125/)
   - Two distinct sheets (`w083` and `w081`, `0.76 mm` apart in the lower two-thirds of **PHerc. 125**) showing stacked rows of Ancient Greek characters.
   - Verified across four independent physical checks: multi-view Dec 23 phase-contrast renders, pixel-aligned reproduction in the independent 2025 absorption scan (`r = +0.93` on `w083`, `r = +0.84` on `w081`), dark blank back-side controls on the exact same 3D meshes, and 3D physical wrap separation.
   - Refined VC3D `tifxyz` meshes (in both `pag1000` and `2025` scan frames) and lossless `4 cm²` renders are attached in [**Release `v0.1.0`**](https://github.com/jpgallegoar/papyrus/releases/tag/v0.1.0).

2. [**`polarity/` — `papyrus-polarity`: Front/Back Sheet Orientation & Offline CT Slice Viewer**](polarity/)
   - Standalone Python package (`pip install ./polarity`) that uses local papyrus fiber texture inside an unmodified 3D CT crop (`<= 2.5 mm`) to pick a consistent front-vs-back normal sign across neighboring crops.
   - Includes a zero-network local HTML CT slice viewer (`python -m papyrus_polarity.view`) and two reproducible scroll crop checks (`PHerc. 211` and `PHerc. 800`) with full hash verification.

---

## Preview — PHerc. 125 (`w083` & `w081`)

![PHerc. 125 Sheet 1 (w083) 4-Panel Verification](discoveries/pherc0125/proof_images/01_PHerc0125_w083_4panel_proof.jpg)

![PHerc. 125 Sheet 2 (w081) 4-Panel Verification](discoveries/pherc0125/proof_images/02_PHerc0125_w081_4panel_proof.jpg)

## License

Released under the [MIT License](LICENSE).
