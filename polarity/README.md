# Papyrus polarity

A CT volume tells you which way a sheet runs. Its normal has two possible signs. If two crops choose different signs, a reader can look at the opposite side of the same sheet across their join. This tool uses the local fiber texture to choose a sign for **one** crop. Its output is a direction. Reading ink requires a separate method.

## Try it

Use Python 3.10 or later in a fresh environment. From the extracted folder run

```sh
python -m pip install .
python -m unittest discover -s tests -v
python -m papyrus_polarity my_cube.npy --microns 9.362 --output direction.npz
python -m papyrus_polarity.view my_cube.npy --microns 9.362 --output inspect.html
```

Use unmodified, unsigned 8-bit isotropic CT at the native reading scale, with the scroll axis first. Order is Z, Y, X throughout, including vectors. The input must be a cube of side 64, 128, 192 or 256 voxels and at most 2.5 mm. Enter the actual pitch in µm. It checks size and does no spatial resampling. Changing the pitch parameter alone cannot adapt the fit to other resolutions. Performance is untested for arbitrary scan energies, inverted brightness, retouched CT, unusual rescaling, or arbitrary rotations of the scroll.

Open the HTML locally. Click a point, use a slider or focus a section and step with arrow keys. Shift moves eight voxels. The raw switch removes color. Teal indicates the chosen sign and amber the opposite one. Color extends into voids. The HTML embeds the whole CT crop, so store it as carefully as the input. There are no network requests in this viewer.

## Reproduce two real examples

Check the [Vesuvius Challenge data terms](https://scrollprize.org/data) before accessing any scans. If you have access, use a local uncompressed Zarr store at its root, or explicitly request the selected public chunks. Output paths must be new.

```sh
python -m papyrus_polarity.demo PHerc0211 --public --save fold.npy
python -m papyrus_polarity.view fold.npy --microns 9.362 --output fold.html
python -m papyrus_polarity.demo PHerc0800 --public --save stack.npy
python -m papyrus_polarity.view stack.npy --microns 8.64 --output stack.html
```

Replace `--public` with `--local path/to/volume.zarr` to work offline. Each example checks every input chunk, the reconstructed crop, reference axis, selected sign, all 21,952 lattice sites and the graph certificate. Source volume names, coordinates, hashes and expected results are in `papyrus_polarity/examples.json`. Public transfer totals 60 MiB. The source package contains no CT.

| Acquisition | First voxel Z, Y, X | Chunks | Sign relative to default | Opposite sites |
| --- | --- | ---: | ---: | ---: |
| PHerc0211 | 8320, 3738, 2617 | 18 | +1 | 12,547 |
| PHerc0800 | 11392, 6349, 3712 | 12 | −1 | 0 |

Look near Z 125, Y 112, X 128 in the first crop. The direction boundary follows a gap near the middle. At Z 64, Y 93, X 192 it cuts across material. The second example shows a bent stack with no split. A split can mark a change of facing within a fold. It can also introduce a sharp artificial edge in an ink prediction. Start with the single signed axis. Use the local map to inspect risky regions.

## Use it in a reader

```python
import numpy as np
from papyrus_polarity import orientation

ct = np.load('fold.npy', allow_pickle=False)
r = orientation(ct, microns=9.362)
if r.has_vote:
    normal = r.axis
    print('Signed reference in ZYX', normal)
print(r.info())
print(r.opposite_weight([[125, 112, 128], [64, 93, 192]]))
```

Pass an optional `reference=` unit vector from the same cube, or use `--reference Z Y X` on the command line. Align unsigned local normals to the chosen `axis` with a dot product before taking depth samples. First verify the depth order expected by your reader on known data. An external normal nearly perpendicular to the texture pole makes the sign unstable.

* `reference` is the supplied unit vector or a structure-tensor estimate with nonnegative Y. `axis = sign * reference`. Reversing an informative reference reverses the sign and preserves the selected axis.
* `texture_axis` is the signed fiber estimate. `alignment` is its dot product with the reference. `strength` is the signed linear response in the fiber basis. Neither magnitude is a calibrated probability. A zero response or alignment sets `has_vote=False`. Ignore the axis and grid in that case. An all-zero crop returns the forward convention with zero strength.
* `lattice` contains ±1 relative to the **reference**. Only a 256³ crop receives a local fit. Other sizes fill the lattice with the single sign. The first node is at (19.5, 19.5, 19.5), with 8-voxel spacing. `opposite_weight(points)` interpolates disagreement with the **chosen sign** trilinearly and extends the nearest node at the edges. Omit the argument for a full float32 volume, which takes 64 MiB for a 256³ cube.
* The integer graph certificate checks the optimum against the original capacities. The final output keeps the global sign if there are no crossings. A low graph cost cannot certify physical correctness.

## Where the sign comes from

The code compares fiber texture along and across the projected scroll axis with brightness asymmetry through the sheet. It computes nine tangent features, five signed through-sheet contrasts and two sets of material weights. These give 90 weighted covariances, odd under normal reversal. A linear ridge fit predicts polarity. For a full 256³ crop the same coefficients also operate on anisotropic local statistics. A six-neighbor binary minimum cut penalizes a reversal more in dense material than in a gap. Processing sees no absolute position, neighboring decision, mesh, ink score or test label.

The training table lists 384 candidate 128³ chunks of PHerc1667 at level 2, 9.596 µm, with half-open coordinates at both level 2 and level 0. Each accepted chunk has an explicit signed unit-vector target. The training labels summarize existing front and back observations. For each candidate, interior labeled points at least eight voxels from the border were compared using the mean CT difference on the two sides at distances 1 through 4 along an initial oriented local normal. The initial polarity combines a local fiber field with the sign of its texture correlation. Use front and opposite boundary samples with at least 32 points per class and absolute deviation of ROC AUC from .5 at least .35. Otherwise use labeled front material and back material at the same minimum count and deviation at least .25. The chosen normal points in the convention with lower through-sheet difference on the front class. There are 167 boundary and 40 material targets, with 177 unused candidates. The table includes the final orientation labels used for fitting. No individual point traces are bundled. Neighboring chunks can share a sheet.

Refitting uses the target vectors directly. It requires 207 individually verified 2 MiB input chunks. Use the PHerc1667 store specified in `papyrus_polarity/face-table.json`, or substitute `--public` for the local option. The command fits a separate file and never replaces the installed coefficients.

```sh
python -m papyrus_polarity.refit fitted.npy --local path/to/volume.zarr
python -c "import numpy as np; from papyrus_polarity.face import coefficients; np.testing.assert_allclose(np.load('fitted.npy',allow_pickle=False),coefficients(),rtol=1e-8,atol=1e-9)"
```

## Evidence and limits

The CPU package reproduced all 630 historical direction choices, local sign maps and graph certificates on two development regions. The largest component difference in the reference axes was 3.79 × 10⁻⁹ or less. Recomputing all 90 coefficients from the original 207 inputs gave maximum absolute error 2.76 × 10⁻¹⁴ or less. These are reproducibility checks.

In the PHerc0211 region, one global sign per crop disagreed with the chosen mesh convention in 538,440 of 13,052,520 supported views. The local partition reduced this to 122,933. It corrected 416,609 and introduced 1,102 disagreements. Opposing observations of the same point across neighboring cubes fell from 492,035 to 192,238 of 7,190,946 pairs. Support required at least a 16-voxel margin and an absolute axial cosine of at least .70. Observations are strongly correlated. A reference mesh has its own orientation convention and cannot by itself establish the writing side. Of 420 crops, 42 split. The PHerc0800 region had zero splits in 210 crops. Both rules agreed with the same mesh convention on all 3,015,803 supported views there. The second region tests preservation only. The examples reproduce two selected decisions. They do not reproduce the entire mesh evaluation.

If the local decision is applied as a hard switch to two ink volumes, it can produce spurious score discontinuities. The visible seam at one fold persisted after overlap blending. The method does not identify letters, guarantee continuity across all cubes or establish that the chosen side carries writing.

## License & Attribution

- **Original Software & Orientation Model (`MIT License`):** All code, CLI tools, offline tests, self-contained HTML inspection viewer template, and the derived 90-coefficient linear orientation fit (`sign-fit.npy`) are original works by Juan Pablo Gallego released under the **MIT License** (see `LICENSE`).
- **Public Vesuvius Challenge Data & Annotations (Not Bundled):** This package bundles **zero raw CT bytes**. Optional reproduction commands (`papyrus_polarity.demo`, `papyrus_polarity.refit`) reference public Vesuvius Challenge micro-CT volumes (`PHerc1667`, `PHerc0211`, `PHerc0800`) and organizer-provided surface/label metadata solely by coordinate and URL. All CT scans remain under their original terms (**CC BY-NC 4.0** by default — cite Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge), and organizer-provided training datasets (`scrollprize/datasets/pherc1667-two-faced`, `scrollprize/datasets/stos`) are attributed under their **MIT** notices; check the official [Vesuvius Challenge Data Terms](https://scrollprize.org/data) before downloading or redistributing any scan data.
