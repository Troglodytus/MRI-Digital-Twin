# MRI Digital Twin

v0.6 — native GRE, spin echo and single-shot EPI, field-specific protocol library, Pulseq workbench and complete configuration files.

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
- Single Load phantom / 3D volume button opens the repository phantoms folder. Choose a quantitative JSON preset, NIfTI or mesh. Built-in quantitative presets and explicitly configured H1 relative PD proxies are scannable; other intensity volumes and meshes remain planning-only. Protocol load/save is separate; existing schema 1/2 files still load and new saves use schema 4. Scanner/simulation settings are not included in sequence JSON; all are recorded with exported acquisitions.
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

The desktop defaults to Auto (CUDA if available, otherwise CPU); the Python API defaults to CPU. No new mandatory dependency. In Simulation/Compute choose Auto or CUDA after installing one CuPy wheel compatible with your NVIDIA driver/toolkit, e.g. `python -m pip install "cupy-cuda12x[ctk]"` (CUDA 12) or `"cupy-cuda13x[ctk]"` (CUDA 13). Do not install both. See https://docs.cupy.dev/en/stable/install.html. FFTs execute on GPU when selected, other field/occupancy calculations and disk-backed data remain CPU; Auto falls back if CUDA initialization fails, runtime errors are reported. Not a fully GPU-resident Bloch solver. Speed depends on FFT size, transfers, VRAM and disk. Large simulations use temporary memmaps and per-coil processing; estimated disk/RAM displayed, optional psutil check. Abrupt termination may leave mri_twin_* temporary folders.

## Export and validation

Select individual products via checkboxes: raw complex k-space [echo,coil,x,y,z] (canonical ascending kx), individual coil images, combined complex/magnitude/phase [echo,x,y,z], multi-echo and individual NIfTI [x,y,z,echo], complex/phase/magnitude Rx maps, tissue labels/fractions, B0 maps (Hz), B1 scale, acquisition mask, mean/RSS magnitude and coherent mean complex/magnitude/phase. Phase is wrapped radians. Coherent echo phase is not a field map. Metadata, affine, ADC timing, readout polarity, echo times and normalization always included. The affine represents voxel centres in scanner mm. Temporary results are cleaned on replacement or normal close. Never commit patient data.

Run `python -m pytest -q`. Tests cover geometry, imports, timing and ADC locations, coil fields, signal evolution, exports, single-slice timing/acquisition, nucleus scaling, phantom labels, shim fit, partial volume, ghosting and k-space mask. Research prototype requiring independent validation; not a validated clinical simulator.

## v0.4.1 NIfTI import and PD proxy

The loader accepts single 3D images, trailing singleton axes and selected frames of 4D images. It preserves the original affine and centers the displayed image. Sheared affine grids are resampled linearly to an orthogonal RAS grid and the change is reported; oblique orthogonal grids retain orientation. If 3D volume rendering raises an error, the planning slices remain available. Complex data are not interpreted as PD.

After loading a real-valued NIfTI, choose planning only or opt into the H1 relative PD proxy. Nonnegative intensities are divided by their global maximum; the normalized image is sampled in scanner coordinates at subvoxel locations. The user supplies uniform T1, T2 and T2* (defaults 1200, 80, 50 ms; illustrative). This is a relative intensity-based model, not an inference of tissue relaxation, susceptibility, fat, or quantitative PD. The image may already contain coil shading and contrast. The normalized PD proxy map can be inspected and exported; metadata records source name, frame, normalization, spatial transform and assumptions. Arbitrary meshes remain planning-only. No absolute calibration or 2H metabolic concentration is inferred.


## v0.5: event-driven Bloch acquisition

Desktop defaults to **Bloch** (Simulation / Compute); Analytical remains available for fast parameter sweeps and the Python API defaults to Analytical for backwards compatibility. The three-echo GRE startup protocol and 64³ matrix are unchanged. Direct 3D is computationally demanding; start with 32×32×1 or 64×64×1, FOV 180×180×2 mm, then increase subvoxel density and matrix. A workload upper bound and confirmation dialog are provided. The cancel button checks at simulation checkpoints and retains the previous completed acquisition.

### Physical model

- Each spatial subvoxel sample has a persistent magnetization vector (Mx, My, Mz), intrinsic/empirical relaxation, chemical shift, local B0/B1 and complex coil reception. Positions are sampled analytically or from the imported PD proxy. No averaging of spin positions before excitation or spatial encoding.
- RF: midpoint piecewise rotations with symmetric relaxation splitting. A reusable affine RF propagator is calculated per spin, using the actual programmed envelope and slice-select gradient during RF. Settings: Auto (rectangular 3D / Hamming-windowed sinc 2D), rectangular, Hamming sinc, Hann sinc, Gaussian, nominal TBW, RF duration and maximum RF timestep. Slice thickness is nominal; the effective profile depends on the pulse and B0/B1. RF bandwidth of arbitrary envelope shapes need not equal the nominal TBW. 2D support defaults to 3× prescribed thickness; set 0 for full object depth if sidelobe/out-of-slice signal matters. 3D remains nonselective.
- RF-off propagation uses exact integrated trapezoid moments and exponential T1/T2 relaxation, not a discretized tiny timestep. Separate actual signed ky/kz phase moments are used per acquired line; rewind moments cancel between TRs. No ideal transverse reset unless explicitly selected.
- GRE preparations: configurable dummy scans, quadratic RF phase cycling (default 117° increment), gradient-only or RF+gradient spoiling, optional ideal transverse reset, linear or centric phase order, repeated averages with continuing magnetization history. Receiver demodulates current RF phase. Nominal acquisition time includes dummy TRs in Bloch mode. No arbitrary sequence/gradient raster yet.
- Direct ADC: sum each spin's complex transverse magnetization times its receive sensitivity at every acquired ADC instant. Readout evolution is factored into reusable spin/time kernels; no forward FFT is used for Bloch raw data. Reconstruction uses the existing FFT and complex sensitivity-weighted combination. Coils are evaluated at spin locations; displayed maps remain nominal FOV voxel-centre maps. Signal is normalized arbitrary units, not absolute voltage.
- Transverse relaxation choices: Effective T2* (irreversible phenomenological decay), Intrinsic T2 (no additional empirical dephasing), Isochromats (T2*) (intrinsic T2 plus deterministic samples of a Lorentzian static frequency distribution, with HWHM=(1/T2*−1/T2)/(2π); finite samples approximate decay and can refocus). Increase isochromats and subvoxel density for convergence. No microscopic susceptibility solver yet.
- Encoded spin support: Prescribed FOV crops; Full phantom includes outside-FOV spins on the same sampling lattice and naturally folds their signal into the encoded FOV (no anti-alias filters or readout oversampling yet). For 2D, independent finite excitation support remains applicable. Nominal tissue fraction and B0/B1 map exports describe the prescribed grid, not the folded signal or actual slice profile.
- CUDA uses CuPy for RF propagators, spin-vector evolution, ADC matrix products and reconstruction FFT. Geometry, coil fields and storage remain CPU. Auto falls back on CUDA initialization failure; runtime errors are reported. Change batch size to manage VRAM. Direct scans can take much longer than real scan time, especially at high resolution. Workload count is not a runtime guarantee.
- **Phase convention migration:** v0.5 uses M+=Mx+iMy and dM/dt=gamma M×B, so positive off-resonance and positive gradients both cause negative phase rotation. The analytical engine's legacy off-resonance sign is corrected to match this convention. Prior phase/k-space exports may differ in off-resonance sign; compare metadata and do not mix silently.
- Export metadata records engine, actual RF step, spin count, spoiling, phase order, preparation, support and relaxation model. Existing artifact controls still work but ghost phase errors and retrospective truncation are imposed models, not hardware-derived artifacts.
- Still missing: susceptibility dipole fields, true multicomponent tissue/quantitative map import, motion, diffusion, flow, exchange, gradient nonlinearities and eddy currents, arbitrary sequence import, physical Tx/receive EM, pTx, real shim coil constraints, local SAR and accelerated imaging. This is a GRE Bloch research reference, not a complete MRI digital twin or a validated clinical simulator.

### NIfTI roundoff repair

If NiBabel raises the specific negative-w² quaternion error, retry with a scoped tolerance of 1e-6 only for tiny negative values. Restore the header-class tolerance immediately and do not modify the source file. Large invalid quaternion errors remain errors. The exact user file was not available for reproduction.

### Tests

Run `python -m pytest -q`. New tests cover RF rotations, relaxation, finite slice profiles, exact signed gradient moments, protocol roundtrip, direct single-spin ADC, support and cancellation, and quaternion retry. Validate CPU/CUDA agreement and convergence at smaller RF timesteps and higher subvoxel density before using results scientifically.


## v0.6 — sequence families and full configurations

The console remains a **research simulator**, not a clinical protocol prescription or scanner-ready implementation. The desktop defaults to Bloch with the original 3-echo 3T GRE. The native JSON protocol schema is now 4, with backward compatibility for versions 1–3.

### Sequence library and native event compiler

Sequence Editor > Protocol library > Apply preset. Choose a magnetic field in General / System. The repository contains 30 matching example JSON files under protocols/examples/ (ten contrasts/families at 1.5T, 3T and 7T). All are editable illustrative simulation protocols, not vendor product sequences. Their modest spatial matrices are intentionally practical for direct ADC simulations; they do not represent recommended clinical spatial resolution.

- GRE: original multiecho acquisition, T1 GRE, T2*-weighted GRE, SWI and QSM source acquisitions. SWI/QSM are processing/contrast applications of complex GRE, not a separate RF family. No final SWI or QSM reconstruction and no susceptibility dipole field yet.
- Spin Echo: finite 90° excitation / adjustable refocusing pulse (default 180°), relative RF phase, slice selection in 2D and actual phase/partition encoding after refocusing. Supports T1, T2 and PD contrasts. One line per TR, not TSE/FSE. Refocusing occurs at TE/2 relative to excitation centre. Select Intrinsic T2 or Isochromats (T2*) for reversible dephasing; Effective T2* is phenomenological irreversible decay.
- EPI: single-shot 2D gradient echo with actual bipolar x readouts, ky blips and programmable echo spacing. TE is centre of ky=0 line; one reconstructed image per shot, not one image per EPI line. The exported epi_adc_times_s and epi_line_polarity arrays record all line times and signs in canonical kx order. No segmented EPI, SE-EPI, DWI, parallel imaging or partial Fourier native presets yet.
- Sequence Editor has compiled RF/gradient/ADC timeline and event table. Native timing remains continuous, not a hardware-rasterized or Pulseq-native export. Unsupported families are not silently simulated as GRE. Analytical mode is limited to GRE.
- SAR estimate for native SE includes both finite RF pulses. SAR still requires calibrated absorption coefficient and is not a clinical safety assessment.

### B0-dependent defaults

The enabled-by-default Adapt contrast defaults on B0 change switch updates the active preset's TR/TE/FA/BW/RF settings, with nearest 1.5/3/7T preset and a best-effort adjustment to configured hardware timing. Geometry and actual hardware limits remain unchanged; invalid timing is still reported. RF carrier, uniform B0 offset, manual shim coefficients and absorption calibration reset. Built-in brain/fat relaxation has illustrative field-dependent scaling; select Fixed 3T to retain reference values. The relative PD proxy gets representative uniform T1/T2/T2* defaults when auto adaptation is enabled, and can be edited in General / System. Disable auto adaptation for controlled experiments changing only B0. At intermediate fields the protocol uses the nearest preset, relaxation interpolates. Larmor and chemical-shift Hz calculations always use the exact B0 and nucleus. Field strength alone does not determine gradient limits or coil calibration.

### Pulseq workbench

Protocol > Pulseq workbench. Uses PyPulseq, already listed in requirements. See https://pulseq.github.io/ and https://github.com/pulseq/pypulseq for the standard and official examples.

- Block creator: add/edit/delete/reorder simultaneous RF, trapezoid Gx/Gy/Gz, ADC and delay events. All enabled gradient axes in one authored block share the programmed ramp/flat/delay. Rectangular or sinc RF, flip, phase, frequency, duration and nominal TBW; ADC dwell, count, phase, frequency and delay. Build generates a standard .seq file using PyPulseq, checks raster/timing and actual configured hardware limits; save source separately. Load FID example gives a minimal editable test sequence.
- Pulseq source: open and edit arbitrary supported .seq files; validate/inspect decoded block list and RF energy. The block creator is not a visual reverse-editor for imported files; edit their Pulseq source or use PyPulseq externally.
- Simulate raw ADC executes decoded RF, piecewise-linear gradients, delays and ADC directly with persistent spin states, actual RF phase/frequency and receiver offsets. Full physical object sampled; native FOV/matrix set numerical lattice density, not sequence geometry. Pulseq file defines all events. Uses CPU or CUDA per settings. Native ghost/truncation/filter controls and native dummy/average settings do not modify imported sequence execution. No arbitrary-trajectory reconstruction, image assignment, motion, diffusion, pTx, RF/ADC overlaps or unsupported extension execution. Invalid or unsupported blocks are rejected. Pulseq phase/frequency conventions and waveform interpretations need independent comparison with reference simulations; not certified scanner interoperability.
- Raw export contains complex raw_adc.npy [coil, chronological ADC sample], adc_times_s.npy, source .seq, metadata, optional advisory Pulseq trajectory. A cancelled/failed run may leave partial files. Native reconstruction/exports are unchanged.

### Full configuration

Complete configuration > Save / Load configuration: versioned JSON snapshot of protocol including FOV, matrix, centre, RF/gradient parameters, all scanner/field/shim/artifact/compute settings, calibration, phantom source and frame/units/PD relaxation, visualization/plane positions/camera, active preset, automatic B0 setting and Pulseq workbench source/blocks. Source NIfTI/mesh files are referenced by relative paths where possible, not embedded; keep the data with the session. Existing acquisitions are not embedded; export results separately. Restore does not apply automatic B0 defaults. Invalid or missing source data are reported. Do not commit identifiable medical data.

### Validation

Added tests for all 30 example timings, SE refocusing, EPI signed gradient moments and raw/image indexing, field adaptation, legacy protocol migration, session roundtrip and optional PyPulseq FID raw-stream acquisition. Run `python -m pytest -q`. Direct ADC remains expensive: O(spins × ADC samples × coils) rather than FFT encoding. No promised runtime improvement in this version. Independent reference comparisons and GPU/CPU convergence are essential.

References: Liu et al., JMRI 2015, doi:10.1002/jmri.24768; ISMRM QSM consensus MRM 2024, doi:10.1002/mrm.30006; Layton et al., MRM 2017, Pulseq; Ravi et al., JOSS 2019, PyPulseq. The example protocols are illustrative design choices, not exact reproductions of vendor presets.

## v0.7 — faster Bloch and heterogeneous ICBM brain phantom

Desktop defaults to **Steady-state FFT** under Simulation / Compute > Bloch encoding. The Python API retains Direct by default; saved sessions retain their settings. The accelerated GRE/SE solver integrates finite RF pulses for each distinct local RF parameter set, solves the longitudinal affine fixed point with complete transverse reset, and computes fine-grid FFTs of actual subvoxel spin contributions. Time nodes approximate decay and off-resonance during ADC; a common complex exponential is exact, residuals are interpolated and an error bound is exported. Increasing max readout nodes improves convergence; using one node per ADC sample eliminates readout interpolation. Nominal scanner time is not runtime. This mode does NOT simulate imperfect spoiling, dummy scan transients or phase-order-dependent contrast; select Direct for those phenomena. EPI and Pulseq continue to use direct ADC. GPU FFT and RF integration supported via CuPy, scatter and geometry remain partly CPU. No measured speedup yet. Use `python -m mri_twin.benchmark` for a matched direct/FFT numerical comparison (long TR, ideal reset) and `python -m pytest -q` for regression tests.\n\nLoad `mni_icbm152_pd_tal_nlin_sym_09a.nii` (or gz) with matching CSF/GM/WM atlas files in the same folder. Accept heterogeneous tissue model when prompted. Maps are aligned in original world coordinates and interpolated if grids differ. The PD-weighted input is used for planning, not mistaken for quantitative PD. The signal uses independent tissue fractions times representative relative PD and relaxation parameters, summed coherently before reconstruction. At 3T CSF: PD 1/T1 4s/T2 2s/T2* .5s; GM .82/1.35/.09/.055; WM .70/.85/.075/.040. Fractions above total one are renormalized, unassigned fraction has no signal. Field-dependent presets apply as before. Spin echo examples select Intrinsic T2 by default; sampled isochromats remain optional. Imported maps and assumptions are saved in sessions and metadata. No measured T1/T2/T2* map importer or independent hMRI validation yet. Uniform PD proxy remains available for other files. The brain atlas does not model skull/scalp or tissue-specific susceptibility.


## v0.8 — parallel imaging and quantitative relaxation maps

- The sidebar below SCAN shows nominal scanner acquisition time, including programmed dummy TRs, averages and actual acquired phase-encoding lines (including embedded ACS). Localizer, calibration outside ACS, patient setup and reconstruction time are excluded. This is not numerical runtime.
- Result views show a synchronized crosshair with a value label in each spatial panel; no multi-echo value block above the plots.
- Routine / Contrast: Off, GRAPPA or volumetric CAIPIRINHA, Ry/Rz, ky shift, ACS rectangle and ridge regularization. Protocol schema 5 retains compatibility with earlier versions. Sessions save the settings. GRAPPA uses rectangular Cartesian undersampling; CAIPIRINHA staggers ky offsets between acquired kz partitions, not simultaneous multislice. The Direct GRE/SE backend executes only selected phase-encoding TRs; the steady-state/analytical FFT backends generate and mask Cartesian samples. EPI acceleration is explicitly unsupported; native k-space truncation and parallel imaging cannot be combined in this release.
- Missing samples are estimated independently for each echo using a compact complex multi-coil kernel calibrated only from fully sampled central ACS data. Acquired samples remain unchanged. Outside-matrix kernel entries are zero padded; small ACS, poor coil geometry and high acceleration can yield residual aliasing/noise. The single receive ring has limited axial sensitivity diversity, so Rz acceleration may be poor. No vendor reconstruction, g-factor map or noise-covariance model yet. Save both acquired kspace (missing entries zero) and reconstructed_kspace; ACS and sampling masks available. Coil-image export uses reconstructed k-space when present.
- General / System > Attach quantitative relaxation maps: load registered quantitative PD/M0 as the planning volume, then attach T1/R1, T2*/R2*, optionally T2/R2. Explicit input units seconds, milliseconds or inverse seconds. Registration must already be correct; mismatched grids are resampled in original world coordinates. Nonfinite, nonpositive and physically inconsistent T2<T2* voxels are excluded from emitting support; valid PD coverage is reported. If no T2 map supplied, intrinsic T2 is assumed max(uniform T2, T2*) and is not measured. The measured map mode preserves relative PD values (global normalization) and per-spin relaxation values in both Bloch modes; analytical GRE is rejected. Quantitative relaxation is not rescaled across B0; current field at attachment is recorded as reference, and field changes warn. Source paths and units are saved in sessions. Result map display and exports include voxel-centre T1/T2/T2* in seconds (display in ms). No susceptibility, measured B0/B1 or intrinsic T2 inference from hMRI R2*.
- Run python -m pytest -q. Added tests for sampling/counts, GRAPPA data consistency, CAIPI lattice, reconstruction sanity, protocol and map conversion. Clinical accuracy, GPU performance and real-data validation are not established.

Parallel imaging reference: Griswold et al., MRM 47:1202–1210 (2002), GRAPPA; Breuer et al., MRM 55:549–556 (2006), doi:10.1002/mrm.20787.

## v0.9 — resizable planning and orthogonal acquisition viewer

- Drag the handles between sidebar and workspace, upper visualization and lower settings, planning rows and each row's two panels, and sequence editor/form/waveform/event table. Planning columns can be resized independently per row. Complete configurations remember splitter positions; older files remain compatible.
- Acquired images open in the four-panel overview. Single-click a panel to expand it or use the top view buttons; Overview returns to the 2×2 layout. Magnitude detail shows axial, sagittal and coronal side by side for 3D acquisitions, axial only for single-slice scans. Phase and selected map detail use the selected plane; k-space remains a frequency-space view with independent kz scroll.
- Left drag navigates the crosshair within a spatial pane and changes the corresponding orthogonal slices. Wheel changes the pane's own normal slice. A short click in overview selects the voxel and opens detail; in detail it only selects the voxel. Shared voxel state and numeric crosshair annotations persist across layouts. Physical voxel aspect is preserved; image artists are updated in place during navigation. Acquired data and physics are unchanged.
