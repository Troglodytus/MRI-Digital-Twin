# MRI Digital Twin

v0.3 — multi-tissue GRE reference acquisition, larger matrices, voxel inspection and selective exports.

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
- Left sidebar: load NIfTI or mesh, choose pure water or concentric water/fat-like phantom, load/save protocol JSON, 3D display options, geometric localizer, SCAN and selective export.
- Top planning workspace: 3D open cylindrical scanner bore, water sphere, 16 equally spaced Rx loops, FOV wireframe; sagittal, axial and coronal slices with shared crosshair positions and FOV overlay.
- Top acquired-images workspace: echo, plane, slice and Rx selection; magnitude, phase, log k-space and receive sensitivity. Fixed magnitude window across echoes (adjustable percentage), click any spatial image for synchronized crosshairs and quantitative voxel values across echoes.
- Bottom tabs: General/System, Sequence Editor (RF/readout/spoiler and waveform preview), Routine/Contrast, Resolution/Geometry, RF/SAR.
- Built-in protocol: 3D spoiled ME-GRE, TE 10/14/18 ms, TR 24 ms, FA 15°, bipolar readout, 500 Hz/pixel, 64³ matrix, 256 mm FOV, 1 ms rectangular nonselective RF. The shipped JSON is in protocols/. Save/load uses versioned protocol JSON (not Siemens or Pulseq formats); scanner settings are independent.
- Localizer fits scanner-axis-aligned FOV to the analytic sphere, mesh bounds or nonzero NIfTI foreground, plus adjustable margin. It is not a simulated MR scout. Imported models are planning-only; no tissue parameters are inferred. Scanning is enabled for the two built-in phantoms.
- Mesh units mm/cm/m; NIfTI physical spacing and orientation retained and centred. Never commit patient data.

## Physics
- SI geometry; viewer mm. Fixed 16-channel ring and 160 mm sphere, 600 mm schematic bore.
- Continuous gradient timing, exact Cartesian DC sample at TE, worst-case phase/partition encodes, per-axis gradient and slew limits, monopolar flyback or bipolar readout; no hardware raster/dead times, no actual slice-select or slab-select pulse.
- Quasi-static analytical circular-loop receive fields; complex receive sensitivity normalized by a shared maximum; no coil loading, coupling or full-wave effects. Fields are evaluated throughout the FOV except within 1.2 mm of the ideal wire filament; shared normalization is based on the maximum inside the object.
- Ideal RF rotation with uniform carrier detuning and ideal spoiled steady state; T1/T2/T2* values provisional; complex phase and effective transverse decay during readout; centered Cartesian FFT and sensitivity-weighted complex reconstruction. No noise, diffusion, susceptibility field, nonuniform B1, absolute SNR or full Bloch time integration. Averages change nominal scan time but not deterministic data. Only R=1. FOV must contain the sphere.
- RF: rectangular pulse peak B1 and B1+rms from flip angle, duration, and TR. If sample absorbed-power calibration k [W/µT²] is provided, average SAR = k * B1+rms² / mass [W/kg]. Without calibration, SAR is unavailable, not zero. Calibration is specific to frequency, load and coil; must be updated if these change. No local SAR, regulatory limits or clinical safety claim.
- Scan time is nominal TR × Ny × Nz × averages, excludes dummy scans and preparation. Simulation runtime is independent.

## Array format (NPY exports)
kspace: [echo,coil,x,y,z] complex64, canonical ascending kx (reverse negative readout to physical ADC order); complex_image/magnitude/phase_rad: [echo,x,y,z]; receive_sensitivity: [coil,x,y,z] relative complex maps; receive_scale_t_per_a restores magnetostatic units; affine_mm maps voxel indices to scanner coordinates; adc_time_from_rf_center_s [echo,x], readout_polarity, te_ms and JSON metadata. Phase convention is explicitly defined in preview.py. Raw signal amplitude is arbitrary normalized units, not receiver voltage.

## v0.3 phantom, memory and exports
- Default GUI phantom: 160 mm diameter water sphere containing a 70 mm diameter concentric fat-like inclusion. Pure water remains selectable. The water has PD=1, T1=3000 ms, T2*=T2=2000 ms; the fat-like region has PD=0.9, T1=350 ms, T2=65 ms, empirical T2*=35 ms and a single resonance at -3.4 ppm from water. These are illustrative effective parameters, not calibrated field-dependent adipose tissue measurements. At 3 T the fat offset is approximately -434 Hz. No multi-peak fat spectrum, explicit susceptibility boundary fields, diffusion, partial-volume supersampling or spatially varying B0 yet.
- Signal is evaluated separately for each tissue, coil and ADC time. The complex contributions are summed in k-space before reconstruction, so chemical shift during bipolar readout is included.
- 64³ is only the default matrix. The editor allows up to 512 per axis. The old 24-million-sample limit is removed. Intermediate acquisition arrays use temporary disk-backed NPY memmaps, with coil-wise processing and slab-wise field generation. The console estimates disk and working RAM; free temporary disk space is checked and available RAM is checked when psutil is installed. Actual performance depends on CPU, memory, disk and matrix size; 512³ is computationally expensive. Temporary files are cleaned on replacement or normal close. Abrupt termination may leave mri_twin_* temporary folders; exported files are independent.
- Export selected data opens a checkbox dialog. Products include exact complex k-space, individual coil images, combined complex/magnitude/phase stacks, complex/magnitude/phase Rx maps, tissue labels, individual echo NIfTI, multi-echo NIfTI, and explicitly labelled across-echo magnitude mean/RSS and coherent complex mean. Each product has its own file(s) in a new export subdirectory. NIfTI uses x,y,z,echo; NPY uses documented axis order. The exact TEs, affine, ADC timing, readout polarity, normalization and metadata are always saved. Do not treat coherent mean phase as a quantitative field map.
- Planning image clicks update the other planes. Acquisition image clicks select a common voxel across magnitude, phase and sensitivity views and across echoes; k-space remains a separate coordinate system.

## Validation
Tests for geometry, import, protocol JSON, exact gradient-integrated ADC locations, timing constraints, SAR algebra, on-axis loop field and small GRE preview. Run locally with `python -m pytest -q`. This is a research prototype and must be independently validated before scientific use.
