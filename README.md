# Papyrus

Papyrus is a collection of open-source tools, 3D meshes, and cross-scan checks for virtual unwrapping in the [Vesuvius Challenge](https://scrollprize.org/).

## What's here

### [PHerc. 125 meshes and wavefront unroller](discoveries/pherc0125/)

We used a lightweight 3-plane normal-grid wavefront unroller (`reproduce/wavefront_normalgrid_unroller.py`) to grow two neighboring sheets, `w083` and `w081`, in the allowed lower two-thirds of PHerc. 125. The sheets are about 0.76 mm apart. We read them with public `reader-v5` weights.

In each mesh, similar patterns appear in the December 2026 phase-contrast and independent August 2025 absorption scans. The reported correlations over two 4 cm² regions are 0.9268 for `w083` and 0.8398 for `w081`. Reverse reads are dimmer and lose foreground rows, but use one pass versus 4–12 forward views. Physical structure can persist in both scans, and we don't claim an expert transcription.

Urim and Thummim won the PHerc. 125 First Letters Prize with `w068-096`. We don't yet know the exact spatial relationship between their winning segment and these sheets. [Release v0.1.0](https://github.com/jpgallegoar/papyrus/releases/tag/v0.1.0) includes ready-to-load VC3D `tixfyz` meshes in both `paq1000` and `2025` coordinate frames.

### [papyrus-polarity](polarity/)

This standalone Python package helps choose a local normal sign from papyrus fiber texture and through-sheet contrast in a single unmodified isotropic 3D CT cube. It supports `64–256³` cubes at native ~8.6–9.6 µm scale (up to ~2.5 mm), flags internal fold crossings with `opposite_weight`, and includes an offline HTML CT slice viewer.

Install with `pip install ./polarity`; open the viewer with `python -m papyrus_polarity.view`.

In a 420-crop PHerc. 211 test, the method reduced disagreement with a reference mesh-orientation convention from 4.13% to 0.94% on supported views. That convention isn't physical ground truth: the tool doesn't identify the ink side or guarantee seam-free continuity across cubes. See [polarity/README.md](polarity/README.md) for details and limits.

## Preview — PHerc. 125 (`w083` and `w081`)

![PHerc. 125 Sheet 1 (w083) 4-Panel Verification](discoveries/pherc0125/proof_images/01_PHerc0125_w083_4panel_proof.jpg)

![PHerc. 125 Sheet 2 (w081) 4-Panel Verification](discoveries/pherc0125/proof_images/02_PHerc0125_w081_4panel_proof.jpg)

## License

Released under the [MIT License](LICENSE).
