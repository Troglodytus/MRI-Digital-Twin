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

    @property
    def larmor_hz(self):
        return GAMMA_HZ_T * self.b0_t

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

    @property
    def voxel_mm(self):
        return tuple(f/n for f,n in zip(self.fov_mm, self.matrix))

    @property
    def scan_time_s(self):
        return self.tr_ms/1000 * self.matrix[1]*self.matrix[2]*self.averages


def save_protocol(path, protocol):
    Path(path).write_text(json.dumps({"schema": 1, "sequence": "3D spoiled ME-GRE",
        "protocol": asdict(protocol)}, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def load_protocol(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if doc.get("schema") != 1 or doc.get("sequence") != "3D spoiled ME-GRE":
        raise ValueError("Unsupported sequence file. Expected MRI Digital Twin GRE schema 1.")
    data = doc["protocol"]
    if set(data) != {f.name for f in fields(Protocol)}:
        raise ValueError("Protocol fields do not match schema 1.")
    for key in ("te_ms", "fov_mm", "matrix", "center_mm"):
        data[key] = tuple(data[key])
    p = Protocol(**data)
    validate_parameters(p)
    return p


def validate_parameters(p):
    for name in ("fov_mm","matrix","center_mm"):
        if len(getattr(p,name)) != 3:
            raise ValueError(f"{name} must have three components.")
    values = [p.tr_ms, p.flip_deg, p.rf_ms, p.bandwidth_hz_px, p.spoiler_cycles,
              *p.te_ms, *p.fov_mm, *p.center_mm, *p.matrix, p.averages]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("All numeric parameters must be finite.")
    if not isinstance(p.name,str) or not p.name.strip():
        raise ValueError("Protocol name is required.")
    if not (1 <= len(p.te_ms) <= 16 and all(t>0 for t in p.te_ms)
            and all(b>a for a,b in zip(p.te_ms,p.te_ms[1:]))):
        raise ValueError("Specify 1–16 positive, strictly increasing echo times.")
    if p.tr_ms<=0 or p.rf_ms<=0 or not 0<p.flip_deg<=180 or p.bandwidth_hz_px<=0:
        raise ValueError("Invalid TR, RF duration, flip angle or bandwidth.")
    if any(f<=0 for f in p.fov_mm) or any(type(n) is not int or n<4 for n in p.matrix):
        raise ValueError("FOV must be positive and matrix dimensions integers >= 4.")
    if type(p.averages) is not int or p.averages<1 or p.spoiler_cycles<0:
        raise ValueError("Invalid averages or spoiler moment.")
    if p.readout not in ("Bipolar","Monopolar"):
        raise ValueError("Unsupported readout polarity.")


def rf_estimate(p,h):
    """Rectangular hard pulse; B1 is rotating component, not linearly polarized peak."""
    b1_ut = np.deg2rad(p.flip_deg)/(2*np.pi*GAMMA_HZ_T*p.rf_ms*1e-3)*1e6
    duty = p.rf_ms/p.tr_ms
    b1_rms = b1_ut*np.sqrt(duty)
    sar = None
    if h.absorption_w_per_ut2 > 0 and h.absorbing_mass_kg > 0:
        sar = h.absorption_w_per_ut2*b1_rms**2/h.absorbing_mass_kg
    return dict(b1_ut=float(b1_ut), duty=duty, b1_rms_ut=float(b1_rms),
                sar_w_kg=None if sar is None else float(sar))


def trapezoid(moment, gmax, slew):
    """Minimum-duration symmetric trapezoid for signed area [T s/m]."""
    a = abs(moment)
    if a < 1e-18:
        return 0.,0.,0.
    peak = min(gmax, math.sqrt(a*slew))
    ramp = peak/slew
    flat = max(0., a/peak-ramp)
    return math.copysign(peak,moment), ramp, flat


def timing(p,h):
    """Worst-case phase-encoding timing, continuous (not hardware rasterized).

    Returns piecewise linear waveforms in seconds, T/m. RF is nonselective.
    Each readout is centred at TE measured from RF centre; ADC on flat top.
    """
    validate_parameters(p)
    vals = list(asdict(h).values())
    if not all(math.isfinite(x) for x in vals) or min(h.b0_t,h.gradient_max_mt_m,
        h.slew_max_t_m_s,h.rf_max_ut,h.absorbing_mass_kg)<=0 or h.absorption_w_per_ut2<0:
        raise ValueError("Invalid scanner hardware settings.")
    gmax=h.gradient_max_mt_m*1e-3
    slew=h.slew_max_t_m_s
    rf=p.rf_ms*1e-3
    tr=p.tr_ms*1e-3
    fov=np.array(p.fov_mm)*1e-3
    n=np.array(p.matrix)
    read=1/p.bandwidth_hz_px
    dwell=read/n[0]
    gx=1/(GAMMA_HZ_T*fov[0]*dwell)
    ramp=gx/slew
    # Exact canonical Cartesian grid: samples at the middle of dwell intervals.
    # Reverse physical ADC order for negative readouts, including even matrices.
    signs=np.array([1 if p.readout=="Monopolar" or i%2==0 else -1 for i in range(len(p.te_ms))])
    dc_index=np.where(signs>0,n[0]//2,n[0]-1-n[0]//2)
    adc_starts=np.array(p.te_ms)*1e-3+rf/2-(dc_index+.5)*dwell
    starts=adc_starts-ramp
    ends=adc_starts+read+ramp
    total_area=gx*(read+ramp)
    # First positive readout must start at the negative edge of the sampled grid.
    first_area=-(n[0]//2)/(GAMMA_HZ_T*fov[0])-gx*(ramp+dwell)/2
    last_area=first_area+total_area if signs[-1]>0 else first_area
    errors=[]
    if gx>gmax+1e-12: errors.append("Readout exceeds maximum gradient amplitude.")
    if rf_estimate(p,h)["b1_ut"]>h.rf_max_ut: errors.append("RF pulse exceeds peak B1 limit.")
    waves={"Gx":[],"Gy":[],"Gz":[]}
    def add(axis,start,peak,rt,flat):
        if abs(peak)>0:
            waves[axis].append((start,start+rt,start+rt+flat,start+2*rt+flat,peak))
        return 2*rt+flat
    def moment(axis,start,area):
        return add(axis,start,*trapezoid(area,gmax,slew))
    ky=n[1]//2/(GAMMA_HZ_T*fov[1])
    kz=n[2]//2/(GAMMA_HZ_T*fov[2])
    pre=max(moment("Gx",rf,first_area),moment("Gy",rf,ky),moment("Gz",rf,kz))
    if starts[0]<rf+pre-1e-10: errors.append("TE1 too short for RF and encoding gradients.")
    for i,(start,end,sign) in enumerate(zip(starts,ends,signs)):
        add("Gx",float(start),sign*gx,ramp,read)
        if i+1<len(starts):
            needed=0.
            if p.readout=="Monopolar":
                needed=moment("Gx",float(end),-total_area)
            if starts[i+1]<end+needed-1e-10:
                errors.append(f"Echo spacing {i+1}–{i+2} too short for readout/flyback.")
    last=float(ends[-1])
    spoiler=p.spoiler_cycles/(GAMMA_HZ_T*(fov[0]/n[0]))
    post=max(moment("Gx",last,-last_area+spoiler),
             moment("Gy",last,-ky),moment("Gz",last,-kz))
    minimum_tr=last+post
    if minimum_tr>tr+1e-10: errors.append("TR too short for final readout, rewinds and spoiler.")
    return dict(errors=errors,waves=waves,rf_s=rf,adc=[(float(c),float(c+read)) for c in adc_starts],
                dwell_s=dwell,readout_mt_m=gx*1e3,min_tr_ms=minimum_tr*1e3,
                rf=rf_estimate(p,h))
