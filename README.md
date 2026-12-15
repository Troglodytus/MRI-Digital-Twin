# MRI Digital Twin

v0.2 — local scanner console with a first idealized 3D Cartesian multi-echo GRE acquisition.

## Windows
```powershell
git pull origin main
.\.venv\Scripts\Activate.ps1
python main.py
```
If imports are missing, use the activated interpreter:
```powershell
python -m pip install numpy scipy matplotlib nibabel pyvista pyvistaqt PyQt6 pytest
python -m pytest -q
```
Do not use bare pip if it points to WindowsApps instead of .venv.

## Console
- Left sidebar: load NIfTI or mesh, restore water, load/save protocol JSON, 3D display options, geometric localizer, SCAN and NPZ export.
- Top planning workspace: 3D open cylindrical scanner bore, water sphere, 16 equally spaced Rx loops, FOV wireframe; sagittal, axial and coronal slices with shared crosshair positions and FOV overlay.
- Top acquired-images workspace: echo selection, axial slice selection, Rx selection, magnitude, phase, log k-space and receive sensitivity.
- Bottom tabs: General/System, Sequence Editor (RF/readout/spoiler and waveform preview), Routine/Contrast, Resolution/Geometry, RF/SAR.
- Built-in protocol: 3D spoiled ME-GRE, TE 10/14/18 ms, TR 24 ms, FA 15°, bipolar readout, 500 Hz/pixel, 64³ matrix, 256 mm FOV, 1 ms rectangular nonselective RF. The shipped JSON is in protocols/. Save/load uses versioned protocol JSON (not Siemens or Pulseq formats); scanner settings are independent.
- Localizer fits scanner-axis-aligned FOV to the analytic sphere, mesh bounds or nonzero NIfTI foreground, plus adjustable margin. It is not a simulated MR scout. Imported models are planning-only; no tissue parameters are inferred. Scanning is enabled for the water sphere only.
- Mesh units mm/cm/m; NIfTI physical spacing and orientation retained and centred. Never commit patient data.

## Physics
- SI geometry; viewer mm. Fixed 16-channel ring and 160 mm sphere, 600 mm schematic bore.
- Continuous gradient timing, exact Cartesian DC sample at TE, worst-case phase/partition encodes, per-axis gradient and slew limits, monopolar flyback or bipolar readout; no hardware raster/dead times, no actual slice-select or slab-select pulse.
- Quasi-static analytical circular-loop receive fields; complex receive sensitivity normalized by a shared maximum; no coil loading, coupling or full-wave effects. Fields are evaluated only within the sphere.
- Ideal RF rotation with uniform carrier detuning and ideal spoiled steady state; T1/T2 values provisional; complex phase and T2 evolution during readout; centered Cartesian FFT and sensitivity-weighted complex reconstruction. No noise, diffusion, susceptibility field, nonuniform B1, absolute SNR or full Bloch time integration. Averages change nominal scan time but not deterministic data. Only R=1. FOV must contain the sphere.
- RF: rectangular pulse peak B1 and B1+rms from flip angle, duration, and TR. If sample absorbed-power calibration k [W/µT²] is provided, average SAR = k * B1+rms² / mass [W/kg]. Without calibration, SAR is unavailable, not zero. Calibration is specific to frequency, load and coil; must be updated if these change. No local SAR, regulatory limits or clinical safety claim.
- Scan time is nominal TR × Ny × Nz × averages, excludes dummy scans and preparation. Simulation runtime is independent.

## NPZ export
kspace: [echo,coil,x,y,z] complex64, canonical ascending kx (reverse negative readout to physical ADC order); complex_image/magnitude/phase_rad: [echo,x,y,z]; receive_sensitivity: [coil,x,y,z] relative complex maps; receive_scale_t_per_a restores magnetostatic units; affine_mm maps voxel indices to scanner coordinates; adc_time_from_rf_center_s [echo,x], readout_polarity, te_ms and JSON metadata. Phase convention is explicitly defined in preview.py. Raw signal amplitude is arbitrary normalized units, not receiver voltage.

## Validation
Tests for geometry, import, protocol JSON, exact gradient-integrated ADC locations, timing constraints, SAR algebra, on-axis loop field and small GRE preview. Run locally with `python -m pytest -q`. This is a research prototype and must be independently validated before scientific use.
