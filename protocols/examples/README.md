# Protocol library — MRI Digital Twin

The Sequence Editor exposes these examples at 1.5 T, 3 T and 7 T. They are **editable research simulation starting points**, not exact Siemens protocols, clinical recommendations or scanner-ready waveforms. The FOV and modest matrices are intentionally practical for direct Bloch simulation.

- ME-GRE: three echoes, 3T default remains 10/14/18 ms, TR 24 ms, FA 15°.
- SWI source acquisition: single-echo GRE. Final SWI processing is not implemented.
- QSM source acquisition: monopolar RF/gradient-spoiled multi-echo GRE, increasing TE range at lower field. No field inversion/QSM reconstruction yet.
- T1 GRE: short TR/TE and higher flip angle, not MPRAGE.
- T2* GRE: long TE, lower flip angle; GRE does not independently encode intrinsic T2.
- T1 Spin Echo, T2 Spin Echo, PD Spin Echo, Spin Echo: finite excitation/refocusing RF and Cartesian readout, one line per TR.
- EPI: single-shot 2D gradient-echo EPI with alternating readouts, ky blips and TE defined at central ky. No diffusion gradient preparation or segmented EPI preset yet.

Use Simulation / Compute > Bloch for SE/EPI. For spin echo, choose intrinsic T2 or sampled isochromats to avoid treating reversible T2* dephasing as irreversible relaxation. Lower matrix/supersampling when testing. RF and gradient timing are validated against the configured hardware.

Sources for the SWI/QSM parameter strategy:
- Liu et al., JMRI 2015, doi:10.1002/jmri.24768, Table 2.
- ISMRM QSM consensus, MRM 2024, doi:10.1002/mrm.30006. The examples here do not claim to satisfy whole-brain resolution, coverage or clinical scan duration recommendations.

The native JSON format is distinct from Pulseq. Use the Pulseq workbench for standard .seq event blocks, arbitrary supported waveforms and raw chronological ADC export.
