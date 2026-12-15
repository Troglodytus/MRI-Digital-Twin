# MRI Digital Twin

v0.4.1 — configurable MRI scanner research prototype: 2D/3D multi-echo GRE, quantitative synthetic phantoms, controlled field errors, shimming, artifacts, and optional CUDA FFT acceleration.

## Start

In the existing Windows PowerShell environment:
```powershell
git pull origin main
.\.venv\Scripts\Activate.ps1
python main.py
python -m pytest -q
```
If imports are missing, install via `python -m pip`, not bare pip.
Core dependencies: NumPy >= 2, SciPy, matplotlib, nibabel, pyvista, pyvistaqt, PyQt6, pytest. Optional psutil checks available RAM.

## Console

- Startup: 160 mm water sphere with a 70 mm fat-like core, 16 Rx channels, 3 T, 1H, three-echo GRE (TE 10/14/18 ms, TR 24 ms, flip 15°, bipolar readout, 64³, 256 mm FOV).
- Single Load phantom / 3D volume button opens the repository phantoms folder. Choose a quantitative JSON preset, NIfTI or mesh. Built-in quantitative presets and explicitly configured H1 relative PD proxies are scannable; other intensity volumes and meshes remain planning-only. Protocol load/save is separate; existing schema 1 files still load and new saves use schema 2. Scanner/simulation settings are not included in sequence JSON; all are recorded with exported acquisitions.
- Planning: 3D bore, phantom, Rx loops, FOV wireframe, sagittal/axial/coronal slices, linked crosshairs, geometric localizer. The localizer preserves prescribed thickness and z centre in 2D.
- Settings: General/System, Sequence Editor, Routine/Contrast, Resolution/Geometry, Adjustments/Shim, Artifacts/Recon, Simulation/Compute, RF/SAR.
- Acquired images: echo/plane/slice/channel selection, shared magnitude window, linked voxel values, phase, k-space, selectable Rx magnitude/phase, B0 pre/post shim, relative B1+, tissue labels, mixed fraction and sampling mask. A single-slice acquisition displays axial results only.

## 2D versus 3D

Set FOV (180,180,2) mm, matrix (128,128,1) for an axial 2D slice at the prescribed z centre. Nz=1 automatically selects 2D; Nz>=2 uses 3D partition encoding. Incomplete coverage in encoded dimensions is a nonblocking warning; the user may confirm and scan. The current model crops signal outside the FOV instead of simulating physical wraparound. Empty acquisitions and invalid timing still report errors. The z FOV may be smaller than the object in 2D. Nominal scan time TR × Ny × Nz × averages excludes preparation.

2D timing uses a nominal TBW=4 windowed sinc pulse, slice-selection gradient and rephaser; RF centre, RF carrier offset for slice position, ADC DC timing, gradient amplitude, slew, peak B1 and TR constraints are calculated. RF amplitude and duty-weighted RMS include the nominal envelope. The signal model is an ideal top-hat selective slab integrated via subvoxel tissue fractions, **not** a Bloch-integrated finite RF slice profile: transition bands, slice-select chemical shift displacement, cross-talk, gradient-induced through-slice phase and relaxation during RF are not modelled. 3D uses nonselective rectangular RF and ideal spoiling. No arbitrary pulse sequence import yet.

## Phantoms

`phantoms/water_fat.json` is the startup phantom; `pure_water.json` is the original water sphere. `brain_ventricles.json` defines a synthetic analytic head with ellipsoidal fatty outer shell, irregular cortical boundary, gray and white matter and curved paired lateral and third water ventricles. It is not a patient atlas or realistic anatomical segmentation. Labels are air=0, water/CSF=1, fat=2, GM-like=3, WM-like=4. Illustrative H1 values (PD relative, T1/T2/T2* in ms): water 1/3000/2000/2000, fat .90/350/65/35 (single peak -3.4 ppm), GM .82/1350/90/55, WM .70/850/75/40. Geometry is generated analytically in SI metres; imported model display uses mm. No clinical calibration.

## Fields, adjustments and artifacts

- B0 error coefficients (ppm at 80 mm from isocentre): linear X/Y/Z, Z2, XY and a local Gaussian perturbation. Uniform B0 offset in Hz is in General/System. B0 maps are frequency offsets at the chosen nucleus and field. Manual shim coefficients add ideal harmonic corrections. Automatic first-order or second-order least-squares fit over the prescribed phantom ROI estimates corrections including Z0. Stats are calculated before scanning and maps exported after scanning. Auto shim is ideal and unconstrained (no physical shim coils/current limits); local perturbations cannot in general be fully corrected.
- B1+ is a relative mean scale and linear X variation; actual local flip angle is propagated into steady-state signal. Magnetostatic analytical 16 Rx fields, no frequency-dependent electromagnetic loading or coupling. B0-dependent excitation and exact voxel echo-centre phase; frequency interpolation approximates off-resonance evolution during ADC only. Large readout bin phase steps are flagged; increase bin count or bandwidth and check convergence.
- Supersampling 1–4 per axis estimates tissue volume fractions (default 2 = 8 samples/voxel). Complex tissue contributions sum before reconstruction; no explicit subvoxel field gradients/dephasing or diffusion. In 2D this includes through-slice tissue sampling.
- Fat chemical shift, effective T2* decay, bipolar readout displacement, alternating ky line-phase ghosting (controlled phase error, not full EPI/motion simulation), reproducible independent complex Gaussian receiver noise, central k-space truncation and optional Hann apodization are implemented. Truncation is retrospective zero-fill and produces Gibbs-like ringing; at 100% a discretized object is not a fully oversampled continuous-domain ringing simulation. No FOV wraparound, patient motion, eddy currents, gradient nonlinearity, susceptibility dipole solver, parallel imaging, absolute SNR or full-wave RF yet.
- Noise is standard deviation per real/imag component in image-equivalent single-coil arbitrary units, scaled by sqrt(N/averages) in the unnormalized FFT. Nominal scan time is unchanged by retrospective truncation.
- Nucleus: H1 (42.57747892 MHz/T) or D2 (6.536 MHz/T); selected gamma changes RF, gradient and Larmor calculations. D2 has relative aqueous tracer concentration and illustrative T1=350 ms, T2=30 ms, T2*=25 ms, with no fat resonance. Not a metabolic spectrum, MRSI or an absolute sensitivity comparison. The same geometry is reused without RF retuning simulation. D2 reference: Pan et al., European Radiology Experimental 2024, doi:10.1186/s41747-024-00464-y; de Graaf et al., NMR in Biomedicine 2021, deuterium metabolic imaging review.
- SAR is only a calibrated average absorbed-power estimate k × B1+rms² / mass. Changing B0, nucleus or phantom invalidates calibration. No local SAR, regulatory or clinical safety claim.

## Optional CUDA

CPU is default; no new mandatory dependency. In Simulation/Compute choose Auto or CUDA after installing one CuPy wheel compatible with your NVIDIA driver/toolkit, e.g. `python -m pip install "cupy-cuda12x[ctk]"` (CUDA 12) or `"cupy-cuda13x[ctk]"` (CUDA 13). Do not install both. See https://docs.cupy.dev/en/stable/install.html. FFTs execute on GPU when selected, other field/occupancy calculations and disk-backed data remain CPU; Auto falls back if CUDA initialization fails, runtime errors are reported. Not a fully GPU-resident Bloch solver. Speed depends on FFT size, transfers, VRAM and disk. Large simulations use temporary memmaps and per-coil processing; estimated disk/RAM displayed, optional psutil check. Abrupt termination may leave mri_twin_* temporary folders.

## Export and validation

Select individual products via checkboxes: raw complex k-space [echo,coil,x,y,z] (canonical ascending kx), individual coil images, combined complex/magnitude/phase [echo,x,y,z], multi-echo and individual NIfTI [x,y,z,echo], complex/phase/magnitude Rx maps, tissue labels/fractions, B0 maps (Hz), B1 scale, acquisition mask, mean/RSS magnitude and coherent mean complex/magnitude/phase. Phase is wrapped radians. Coherent echo phase is not a field map. Metadata, affine, ADC timing, readout polarity, echo times and normalization always included. The affine represents voxel centres in scanner mm. Temporary results are cleaned on replacement or normal close. Never commit patient data.

Run `python -m pytest -q`. Tests cover geometry, imports, timing and ADC locations, coil fields, signal evolution, exports, single-slice timing/acquisition, nucleus scaling, phantom labels, shim fit, partial volume, ghosting and k-space mask. Research prototype requiring independent validation; not a validated clinical simulator.

## v0.4.1 NIfTI import and PD proxy

The loader accepts single 3D images, trailing singleton axes and selected frames of 4D images. It preserves the original affine and centers the displayed image. Sheared affine grids are resampled linearly to an orthogonal RAS grid and the change is reported; oblique orthogonal grids retain orientation. If 3D volume rendering raises an error, the planning slices remain available. Complex data are not interpreted as PD.

After loading a real-valued NIfTI, choose planning only or opt into the H1 relative PD proxy. Nonnegative intensities are divided by their global maximum; the normalized image is sampled in scanner coordinates at subvoxel locations. The user supplies uniform T1, T2 and T2* (defaults 1200, 80, 50 ms; illustrative). This is a relative intensity-based model, not an inference of tissue relaxation, susceptibility, fat, or quantitative PD. The image may already contain coil shading and contrast. The normalized PD proxy map can be inspected and exported; metadata records source name, frame, normalization, spatial transform and assumptions. Arbitrary meshes remain planning-only. No absolute calibration or 2H metabolic concentration is inferred.
