"""Native Cartesian event compiler. SI seconds, T/m, Hz; RF phase radians.

GRE retains the existing compiler. Spin echo and single-shot GRE-EPI use
a timeline of RF events, trapezoids and ADC windows with explicit line labels.
Continuous timing, not a scanner raster or scanner-ready Pulseq export.
"""
from dataclasses import replace
import numpy as np
from .planning_geometry import slice_center_projection
from .protocol import validate_parameters,rf_estimate,trapezoid,gre_timing


def compile_sequence(p,h,ky_index=None,kz_index=None):
    if p.family=="GRE":return gre_timing(p,h,ky_index,kz_index)
    validate_parameters(p)
    # Reuse base hardware validation and calibrated excitation envelope.
    base=replace(p,family="GRE")
    check=gre_timing(base,h,ky_index=0,kz_index=0)
    gamma=h.gamma_hz_t; gmax=h.gradient_max_mt_m*.001; slew=h.slew_max_t_m_s
    nx,ny,nz=p.matrix; f=np.array(p.fov_mm)*.001
    tr=p.tr_ms*.001; rf=p.rf_ms*.001; read=1/p.bandwidth_hz_px; dwell=read/nx
    gx=1/(gamma*f[0]*dwell); ramp=gx/slew
    gz=p.rf_tbw/(gamma*rf*f[2]) if p.is_2d else 0.
    sr=gz/slew; rf0=sr; center=rf0+rf/2
    waves={k:[] for k in ("Gx","Gy","Gz")}; errors=[]; pulses=[]; adc=[]; labels=[]
    def add(key,start,peak,rt,flat):
        if abs(peak)>0:waves[key].append((start,start+rt,start+rt+flat,start+2*rt+flat,peak))
        return 2*rt+flat
    def moment(key,start,area):return add(key,start,*trapezoid(area,gmax,slew))
    def pulse(start,proto,g,phase,role):
        r=rf_estimate(proto,h)
        pulses.append(dict(start=start,duration=proto.rf_ms*.001,gradient=g,phase=phase,role=role,
            rf=r,protocol=proto))
        if r["b1_ut"]>h.rf_max_ut:errors.append(f"{role} exceeds peak RF B1 limit.")
        if abs(g)>gmax:errors.append(f"{role} slice gradient exceeds limit.")
    if gx>gmax:errors.append("Readout exceeds maximum gradient amplitude.")
    add("Gz",0,gz,sr,rf); pulse(rf0,base,gz,0.,"Excitation")
    t0=rf0+rf+sr
    # Rephase excitation slice gradient.
    t0+=moment("Gz",t0,-gz*(rf+sr)/2)
    first_area=-(nx//2)/(gamma*f[0])-gx*(ramp+dwell)/2
    full_area=gx*(read+ramp)
    ky=(ny//2 if ky_index is None else ky_index)
    kz=(nz//2 if kz_index is None else kz_index)
    if p.family=="Spin Echo":
        # Slice-selective refocusing in 2D, hard refocusing in 3D.
        ref=replace(base,flip_deg=p.refocus_deg,rf_ms=p.refocus_ms)
        rr=p.refocus_ms*.001
        gr=p.rf_tbw/(gamma*rr*f[2]) if p.is_2d else 0.
        ramp_r=gr/slew
        rc=center+p.te_ms[0]*.0005
        rs=rc-rr/2
        if rs-ramp_r<t0-1e-10:errors.append("Refocusing pulse overlaps excitation/rephaser; increase TE.")
        add("Gz",rs-ramp_r,gr,ramp_r,rr)
        pulse(rs,ref,gr,np.deg2rad(p.refocus_phase_deg),"Refocusing")
        t0=rs+rr+ramp_r
        # The symmetric refocusing gradient cancels for the primary echo.
        # All imaging moments occur after refocusing.
        pre=max(moment("Gx",t0,first_area),moment("Gy",t0,ky/(gamma*f[1])),
            moment("Gz",t0,kz/(gamma*f[2])))
        dc=center+p.te_ms[0]*.001
        a=dc-(nx//2+.5)*dwell; start=a-ramp
        if start<t0+pre-1e-10:errors.append("TE too short for refocusing and encoding.")
        duration=add("Gx",start,gx,ramp,read); last=start+duration
        adc.append((a,a+read)); labels.append((ky+ny//2,kz+nz//2,1))
        post=max(moment("Gx",last,-first_area-full_area+p.spoiler_cycles/(gamma*p.voxel_mm[0]*.001)),
                 moment("Gy",last,-ky/(gamma*f[1])),moment("Gz",last,-kz/(gamma*f[2])))
    else:
        # Single shot EPI: full Cartesian ky traversal with bipolar readout.
        spacing=p.epi_spacing_ms*.001
        pre=max(moment("Gx",t0,first_area),moment("Gy",t0,-(ny//2)/(gamma*f[1])))
        last=0.
        for y in range(ny):
            sign=1 if y%2==0 else -1
            dc=center+p.te_ms[0]*.001+(y-ny//2)*spacing
            idx=nx//2 if sign>0 else nx-1-nx//2
            a=dc-(idx+.5)*dwell; start=a-ramp
            if y==0 and start<t0+pre-1e-10:errors.append("EPI TE too short for the first line; increase TE or bandwidth.")
            if y>0:
                blip=moment("Gy",last,1/(gamma*f[1]))
                if start<last+blip-1e-10:errors.append("EPI echo spacing too short for readout and phase blip.")
            last=start+add("Gx",start,sign*gx,ramp,read)
            adc.append((a,a+read)); labels.append((y,0,sign))
        xend=first_area+(full_area if ny%2 else 0)
        yend=(ny-1-ny//2)/(gamma*f[1])
        post=max(moment("Gx",last,-xend+p.spoiler_cycles/(gamma*p.voxel_mm[0]*.001)),moment("Gy",last,-yend))
    mintr=last+post
    if mintr>tr+1e-10:errors.append("TR too short for sequence events.")
    for key,events in waves.items():
        events.sort()
        if any(b[0]<a[3]-1e-10 for a,b in zip(events,events[1:])):errors.append(f"Overlapping {key} events.")
    energy=sum(q["rf"]["b1_rms_ut"]**2*tr for q in pulses)
    rms=np.sqrt(energy/tr); peak=max(q["rf"]["b1_ut"] for q in pulses)
    sar=h.absorption_w_per_ut2*rms*rms/h.absorbing_mass_kg if h.absorption_w_per_ut2>0 else None
    r=dict(check["rf"],b1_ut=peak,b1_rms_ut=float(rms),duty=sum(q["duration"] for q in pulses)/tr,sar_w_kg=sar)
    return dict(errors=list(dict.fromkeys(errors)),waves=waves,rf_s=rf,rf_start_s=rf0,rf_center_s=center,
        slice_gradient_mt_m=gz*1000,rf_carrier_hz=h.carrier_hz+gamma*gz*slice_center_projection(p)*.001,
        adc=adc,adc_labels=labels,rf_events=pulses,dwell_s=dwell,readout_mt_m=gx*1000,
        min_tr_ms=mintr*1000,rf=r)
