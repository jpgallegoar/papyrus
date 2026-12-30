# Papyrus

Open-source tools, 3D surface meshes, and multi-scan verification scripts for virtual unwrapping in the [Vesuvius Challenge](https://scrollprize.org/).

## Contents

1. [**`discoveries/pherc0125/` — PHerc. 125: Automated 3-Plane Wavefront Unrolling & Dual-Scan `tifxyz` Meshes (`w083` & `w081`)**](discoveries/pherc0125/)
   - Lightweight 3-plane normal-grid wavefront unroller (`reproduce/wavefront_normalgrid_unroller.py`) plus two neighboring refined sheets (`w083` and `w081`, `~0.76 mm` apart in the allowed lower two-thirds of **PHerc. 125**) read with public `reader-v5` weights and cross-checked against the independent 2025 absorption scan (`r = +0.9268` on `w083`, `r = +0.8398` on `w081`).
   - Lands independently inside the `w068–096` winding band where team **Urim and Thummim** just won the `PHerc. 125` First Letters Prize (announced Dec 28, 2026), and provides ready-to-load VC3D `tifxyz` meshes in **both** `pag1000` and `2025` coordinate frames in [**Release `v0.1.0`**](https://github.com/jpgallegoar/papyrus/releases/tag/v0.1.0).

2. [**`polarity/` — `papyrus-polarity`: Local Fiber-Texture Normal Sign Selector & Offline CT Slice Viewer**](polarity/)
   - Standalone Python package (`pip install ./polarity`) that uses local papyrus fiber texture and through-sheet contrast inside a single unmodified isotropic 3D CT cube (`64³–256³`, `<= 2.5 mm`, native `~8.6–9.6 µm` scale) to choose a normal sign and flag internal fold crossings (`opposite_weight`), plus an offline zero-network HTML CT slice viewer (`python -m papyrus_polarity.view`).
   - *Scope:* Estimates an orientation convention per crop (reducing disagreement with a reference mesh convention on a 420-crop `PHerc0211` test region from `4.13%` to `0.94%` of supported views); it does not identify which face carries ink or guarantee seam-free cross-cube continuity on its own. See [`polarity/README.md`](polarity/README.md) for full details and limits.

---

## Preview — PHerc. 125 (`w083` & `w081`)

![PHerc. 125 Sheet 1 (w083) 4-Panel Verification](discoveries/pherc0125/proof_images/01_PHerc0125_w083_4panel_proof.jpg)

![PHerc. 125 Sheet 2 (w081) 4-Panel Verification](discoveries/pherc0125/proof_images/02_PHerc0125_w081_4panel_proof.jpg)

## License

Released under the [MIT License](LICENSE).
