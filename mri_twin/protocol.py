"""Versioned scanner/protocol settings, ideal Cartesian GRE timing and RF estimates.

All public parameter names include units. No clinical safety claims.
"""
from dataclasses import dataclass, asdict, fields
import json
from pathlib import Path
import math
import numpy as np

GAMMA_HZ_T = 42.57747892e6


@dataclass
class Hardware:
    b0_t: float = 3.0
    gradient_max_mt_m: float = 80.0
    slew_max_t_m_s: float = 200.0
    rf_max_ut: float = 20.0
    carrier_offset_hz: float = 0.0
    uniform_b0_offset_hz: float = 0.0
    absorption_w_per_ut2: float = 0.0  # zero means no calibration
    absorbing_mass_kg: float = 2.14466
    nucleus: str = "1H"
    d2_relative_concentration: float = 1.0
    # Field errors and manual shim coefficients in ppm at 80 mm reference radius.
    b0_x_ppm: float = 0.0
    b0_y_ppm: float = 0.0
    b0_z_ppm: float = 0.0
    b0_z2_ppm: float = 0.0
    b0_xy_ppm: float = 0.0
    b0_local_ppm: float = 0.0
    shim_mode: str = "Off"
    shim_zero_ppm: float = 0.0
    shim_x_ppm: float = 0.0
    shim_y_ppm: float = 0.0
    shim_z_ppm: float = 0.0
    shim_z2_ppm: float = 0.0
    shim_xy_ppm: float = 0.0
    b1_scale: float = 1.0
    b1_x_pct: float = 0.0
    supersampling: int = 2
    field_bins: int = 8
    ghost_deg: float = 0.0
    noise_std: float = 0.0
    seed: int = 42
    kspace_fraction_pct: float = 100.0
    apodization: str = "None"
    fft_backend: str = "CPU"
    simulation_engine: str = "Analytical"
    tissue_defaults: str = "Field-dependent"
    bloch_rf_step_us: float = 10.0
    bloch_slice_extent: int = 3  # multiples of slice thickness; 0 = full object
    bloch_isochromats: int = 5
    bloch_decay: str = "Effective T2*"
    bloch_support: str = "Prescribed FOV"
    bloch_chunk_spins: int = 16384
    bloch_encoding: str = "Direct"
    bloch_readout_nodes: int = 17
    ai_preview_matrix: int = 96  # largest axis, 0 keeps full resolution
    ai_preview_supersampling: int = 1  # 0 preserves requested samples
    pcfm_code_path: str = ""
    pcfm_checkpoint: str = ""

    @property
    def gamma_hz_t(self):
        return 6.536e6 if self.nucleus == "2H" else GAMMA_HZ_T

    @property
    def larmor_hz(self):
        return self.gamma_hz_t * self.b0_t

    @property
    def carrier_hz(self):
        return self.larmor_hz + self.carrier_offset_hz


@dataclass
class Protocol:
    name: str = "3D ME-GRE"
    tr_ms: float = 24.0
    te_ms: tuple = (10.0, 14.0, 18.0)
    flip_deg: float = 15.0
    rf_ms: float = 1.0
    bandwidth_hz_px: float = 500.0
    fov_mm: tuple = (256.0, 256.0, 256.0)
    matrix: tuple = (64, 64, 64)
    center_mm: tuple = (0.0, 0.0, 0.0)
    averages: int = 1
    readout: str = "Bipolar"
    spoiler_cycles: float = 2.0
    rf_spoiling_deg: float = 117.0
    dummy_scans: int = 32
    spoiling: str = "RF + gradient"
    phase_order: str = "Linear"
    rf_shape: str = "Auto"
    rf_tbw: float = 4.0
    family: str = "GRE"
    refocus_deg: float = 180.0
    refocus_ms: float = 4.0
    refocus_phase_deg: float = 90.0
    epi_spacing_ms: float = 1.5
    parallel_mode: str = "Off"
    accel_y: int = 2
    accel_z: int = 1
    caipi_shift: int = 1
    acs_y: int = 24
    acs_z: int = 16
    grappa_lambda: float = .001
    mp_cycle_ms: float = 5000.
    mp_ti1_ms: float = 700.
    mp_ti2_ms: float = 2500.
    mp_flip2_deg: float = 5.
    mp_inversion_efficiency: float = .96
    mp_inversion_ms: float = 10.
    orientation_deg: tuple = (0.,0.,0.)  # extrinsic XYZ; scanner-world directions

    @property
    def is_2d(self):
        return self.matrix[2] == 1

    @property
    def voxel_mm(self):
        return tuple(f/n for f,n in zip(self.fov_mm, self.matrix))

    @property
    def scan_time_s(self):
        return (self.mp_cycle_ms if self.family=="MP2RAGE" else self.tr_ms)/1000 * self.shots_per_average*self.averages

    @property
    def shots_per_average(self):
        from .parallel import acquisition_stats
        return acquisition_stats(self)["shots_per_average"]


def save_protocol(path, protocol):
    Path(path).write_text(json.dumps({"schema": 7, "sequence": "MRI acquisition",
        "protocol": asdict(protocol)}, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def load_protocol(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if (doc.get("schema"),doc.get("sequence")) not in ((1,"3D spoiled ME-GRE"),(2,"spoiled ME-GRE"),(3,"spoiled ME-GRE"),(4,"MRI acquisition"),(5,"MRI acquisition"),(6,"MRI acquisition"),(7,"MRI acquisition")):
        raise ValueError("Unsupported MRI Digital Twin protocol schema.")
    data = doc["protocol"]
    names={f.name for f in fields(Protocol)}
    added={"rf_spoiling_deg","dummy_scans","spoiling","phase_order","rf_shape","rf_tbw"}
    family_fields={"family","refocus_deg","refocus_ms","refocus_phase_deg","epi_spacing_ms"}
    parallel_fields={"parallel_mode","accel_y","accel_z","caipi_shift","acs_y","acs_z","grappa_lambda"}
    mp_fields={x for x in names if x.startswith("mp_")}
    if doc["schema"]<7:names.discard("orientation_deg")
    if doc["schema"]<6:names-=mp_fields
    expected=names if doc["schema"]>=5 else names-parallel_fields if doc["schema"]==4 else names-parallel_fields-family_fields if doc["schema"]==3 else names-parallel_fields-family_fields-added
    if set(data)!=expected:
        raise ValueError("Protocol fields do not match supported schema.")
    for key in ("te_ms", "fov_mm", "matrix", "center_mm"):
        data[key] = tuple(data[key])
    if "orientation_deg" in data:data["orientation_deg"]=tuple(data["orientation_deg"])
    p = Protocol(**data)
    validate_parameters(p)
    return p


def validate_parameters(p):
    from .parallel import validate_parallel
    validate_parallel(p)
    for name in ("fov_mm","matrix","center_mm","orientation_deg"):
        if len(getattr(p,name)) != 3:
            raise ValueError(f"{name} must have three components.")
    values = [p.tr_ms, p.flip_deg, p.rf_ms, p.bandwidth_hz_px, p.spoiler_cycles,
              *p.te_ms, *p.fov_mm, *p.center_mm, *p.orientation_deg, *p.matrix, p.averages,p.rf_spoiling_deg,p.dummy_scans,p.rf_tbw,p.refocus_deg,p.refocus_ms,p.refocus_phase_deg,p.epi_spacing_ms]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("All numeric parameters must be finite.")
    if not isinstance(p.name,str) or not p.name.strip():
        raise ValueError("Protocol name is required.")
    if not (1 <= len(p.te_ms) <= 16 and all(t>0 for t in p.te_ms)
            and all(b>a for a,b in zip(p.te_ms,p.te_ms[1:]))):
        raise ValueError("Specify 1–16 positive, strictly increasing echo times.")
    if p.tr_ms<=0 or p.rf_ms<=0 or not 0<p.flip_deg<=180 or p.bandwidth_hz_px<=0:
        raise ValueError("Invalid TR, RF duration, flip angle or bandwidth.")
    if any(f<=0 for f in p.fov_mm) or any(type(n) is not int or n<4 for n in p.matrix[:2]) or type(p.matrix[2]) is not int or p.matrix[2]<1:
        raise ValueError("FOV must be positive and matrix x/y >= 4 and z >= 1.")
    if type(p.averages) is not int or p.averages<1 or p.spoiler_cycles<0:
        raise ValueError("Invalid averages or spoiler moment.")
    if type(p.dummy_scans) is not int or p.dummy_scans<0 or p.spoiling not in ("RF + gradient","Gradient only","Ideal transverse reset") or p.phase_order not in ("Linear","Centric"):
        raise ValueError("Invalid preparation, spoiling or phase ordering.")
    if p.rf_shape not in ("Auto","Rectangular","Hamming sinc","Hann sinc","Gaussian") or not 1<=p.rf_tbw<=12:
        raise ValueError("Invalid RF shape or nominal time-bandwidth product.")
    if p.family not in ("GRE","Spin Echo","EPI","MP2RAGE") or not 0<p.refocus_deg<=180 or p.refocus_ms<=0 or p.epi_spacing_ms<=0:
        raise ValueError("Invalid acquisition family or refocusing/EPI settings.")
    if p.family=="MP2RAGE":
        if p.is_2d or p.parallel_mode!="Off" or p.phase_order!="Linear" or p.readout!="Monopolar":raise ValueError("MP2RAGE currently requires fully sampled 3D linear partition encoding.")
        if not all(math.isfinite(x) for x in (p.mp_cycle_ms,p.mp_ti1_ms,p.mp_ti2_ms,p.mp_flip2_deg,p.mp_inversion_efficiency,p.mp_inversion_ms)) or not 0<p.mp_ti1_ms<p.mp_ti2_ms<p.mp_cycle_ms or not 0<p.mp_flip2_deg<=90 or not 0<p.mp_inversion_efficiency<=1 or p.mp_inversion_ms<=0:raise ValueError("Invalid MP2RAGE parameters.")
    if p.family!="GRE" and len(p.te_ms)!=1:raise ValueError("Spin Echo, EPI and MP2RAGE require one nominal GRE/readout TE.")
    if p.family=="EPI" and not p.is_2d:raise ValueError("Single-shot EPI currently requires Nz=1.")
    if p.readout not in ("Bipolar","Monopolar"):
        raise ValueError("Unsupported readout polarity.")


def rf_envelope(p,x):
    """Signed RF envelope on normalized time [-.5,.5]."""
    shape=p.rf_shape
    if shape=="Auto":shape="Hamming sinc" if p.is_2d else "Rectangular"
    if shape=="Rectangular":return np.ones_like(x)
    if shape=="Gaussian":return np.exp(-.5*(x/.16)**2)
    window=.54+.46*np.cos(2*np.pi*x) if shape=="Hamming sinc" else .5+.5*np.cos(2*np.pi*x)
    return np.sinc(p.rf_tbw*x)*window


def rf_estimate(p,h):
    """Nominal rectangular 3D or windowed sinc 2D RF envelope; B1+ rotating component."""
    # For 2D, nominal TBW=4 windowed sinc pulse (ideal slab signal model).
    x=np.linspace(-.5,.5,257)
    envelope=rf_envelope(p,x)
    mean_area=np.trapezoid(envelope,x)
    mean_power=np.trapezoid(envelope**2,x)
    b1_ut = np.deg2rad(p.flip_deg)/(2*np.pi*h.gamma_hz_t*p.rf_ms*1e-3*mean_area)*1e6
    duty = p.rf_ms/p.tr_ms
    b1_rms = b1_ut*np.sqrt(duty*mean_power)
    sar = None
    if h.absorption_w_per_ut2 > 0 and h.absorbing_mass_kg > 0:
        sar = h.absorption_w_per_ut2*b1_rms**2/h.absorbing_mass_kg
    return dict(b1_ut=float(b1_ut), duty=duty, b1_rms_ut=float(b1_rms),
                sar_w_kg=None if sar is None else float(sar), envelope=envelope)


def trapezoid(moment, gmax, slew):
    """Minimum-duration symmetric trapezoid for signed area [T s/m]."""
    a = abs(moment)
    if a < 1e-18:
        return 0.,0.,0.
    peak = min(gmax, math.sqrt(a*slew))
    ramp = peak/slew
    flat = max(0., a/peak-ramp)
    return math.copysign(peak,moment), ramp, flat


def timing(p,h,ky_index=None,kz_index=None):
    if any(p.orientation_deg):
        from dataclasses import replace
        from .planning_geometry import rotation
        # L1 row norm bounds physical per-axis gradient/slew for arbitrary signed logical moments.
        scale=float(np.max(np.sum(np.abs(rotation(p)),axis=1)))
        h=replace(h,gradient_max_mt_m=h.gradient_max_mt_m/scale,slew_max_t_m_s=h.slew_max_t_m_s/scale)
    if p.family=="MP2RAGE":
        from .mp2rage import mp_timing
        return mp_timing(p,h)
    if p.family!="GRE":
        from .sequence_events import compile_sequence
        return compile_sequence(p,h,ky_index,kz_index)
    return gre_timing(p,h,ky_index,kz_index)


def gre_timing(p,h,ky_index=None,kz_index=None):
    """Worst-case phase-encoding timing, continuous (not hardware rasterized).

    Returns piecewise linear waveforms in seconds, T/m. RF is nominally slice-selective for Nz=1, nonselective otherwise.
    Each readout is centred at TE measured from RF centre; ADC on flat top.
    """
    validate_parameters(p)
    vals = [v for v in asdict(h).values() if not isinstance(v,str)]
    if not all(math.isfinite(x) for x in vals) or min(h.b0_t,h.gradient_max_mt_m,
        h.slew_max_t_m_s,h.rf_max_ut,h.absorbing_mass_kg)<=0 or h.absorption_w_per_ut2<0:
        raise ValueError("Invalid scanner hardware settings.")
    if h.nucleus not in ('1H','2H'): raise ValueError('Unsupported nucleus.')
    from .planning_geometry import slice_center_projection
    gamma=h.gamma_hz_t
    gmax=h.gradient_max_mt_m*1e-3
    slew=h.slew_max_t_m_s
    rf=p.rf_ms*1e-3
    tr=p.tr_ms*1e-3
    fov=np.array(p.fov_mm)*1e-3
    n=np.array(p.matrix)
    read=1/p.bandwidth_hz_px
    dwell=read/n[0]
    gx=1/(gamma*fov[0]*dwell)
    gz_slice=p.rf_tbw/(gamma*rf*fov[2]) if p.is_2d else 0.
    slice_ramp=gz_slice/slew
    rf_start=slice_ramp
    rf_end=rf_start+rf
    encoding_start=rf_end+slice_ramp
    ramp=gx/slew
    # Exact canonical Cartesian grid: samples at the middle of dwell intervals.
    # Reverse physical ADC order for negative readouts, including even matrices.
    signs=np.array([1 if p.readout=="Monopolar" or i%2==0 else -1 for i in range(len(p.te_ms))])
    dc_index=np.where(signs>0,n[0]//2,n[0]-1-n[0]//2)
    adc_starts=np.array(p.te_ms)*1e-3+rf_start+rf/2-(dc_index+.5)*dwell
    starts=adc_starts-ramp
    ends=adc_starts+read+ramp
    total_area=gx*(read+ramp)
    # First positive readout must start at the negative edge of the sampled grid.
    first_area=-(n[0]//2)/(gamma*fov[0])-gx*(ramp+dwell)/2
    last_area=first_area+total_area if signs[-1]>0 else first_area
    errors=[]
    if gz_slice>gmax+1e-12: errors.append("Slice-selection gradient exceeds maximum; increase thickness or RF duration.")
    if gx>gmax+1e-12: errors.append("Readout exceeds maximum gradient amplitude.")
    if rf_estimate(p,h)["b1_ut"]>h.rf_max_ut: errors.append("RF pulse exceeds peak B1 limit.")
    waves={"Gx":[],"Gy":[],"Gz":[]}
    def add(axis,start,peak,rt,flat):
        if abs(peak)>0:
            waves[axis].append((start,start+rt,start+rt+flat,start+2*rt+flat,peak))
        return 2*rt+flat
    def moment(axis,start,area):
        return add(axis,start,*trapezoid(area,gmax,slew))
    ky=(n[1]//2 if ky_index is None else ky_index)/(gamma*fov[1])
    kz=(n[2]//2 if kz_index is None else kz_index)/(gamma*fov[2])
    if p.is_2d:
        add("Gz",0.,gz_slice,slice_ramp,rf)
        z_pre=moment("Gz",encoding_start,-gz_slice*(rf+slice_ramp)/2)
    else:
        z_pre=moment("Gz",encoding_start,kz)
    pre=max(moment("Gx",encoding_start,first_area),moment("Gy",encoding_start,ky),z_pre)
    if starts[0]<encoding_start+pre-1e-10: errors.append("TE1 too short for RF and encoding gradients.")
    for i,(start,end,sign) in enumerate(zip(starts,ends,signs)):
        add("Gx",float(start),sign*gx,ramp,read)
        if i+1<len(starts):
            needed=0.
            if p.readout=="Monopolar":
                needed=moment("Gx",float(end),-total_area)
            if starts[i+1]<end+needed-1e-10:
                errors.append(f"Echo spacing {i+1}–{i+2} too short for readout/flyback.")
    last=float(ends[-1])
    spoiler=p.spoiler_cycles/(gamma*(fov[0]/n[0]))
    post=max(moment("Gx",last,-last_area+spoiler),
             moment("Gy",last,-ky),moment("Gz",last,-kz))
    minimum_tr=last+post
    if minimum_tr>tr+1e-10: errors.append("TR too short for final readout, rewinds and spoiler.")
    return dict(errors=errors,waves=waves,rf_s=rf,rf_start_s=rf_start,rf_center_s=rf_start+rf/2,slice_gradient_mt_m=gz_slice*1e3,rf_carrier_hz=h.carrier_hz+gamma*gz_slice*slice_center_projection(p)*1e-3,adc=[(float(c),float(c+read)) for c in adc_starts],
                dwell_s=dwell,readout_mt_m=gx*1e3,min_tr_ms=minimum_tr*1e3,
                rf=rf_estimate(p,h))
