"""Editable example protocols, not vendor product sequences or clinical advice."""
from dataclasses import replace
from .protocol import Protocol,timing

PRESET_NAMES=("ME-GRE","SWI","QSM","T1 GRE","T2* GRE","T1 Spin Echo","T2 Spin Echo","PD Spin Echo","Spin Echo","EPI","MP2RAGE")


def field_key(b0):return min((1.5,3.,7.),key=lambda x:abs(x-b0))


def relaxation_defaults(b0):
    """Illustrative brain proxy values in seconds, linearly interpolated."""
    import numpy as np
    return tuple(float(np.interp(b0,[1.5,3,7],v)) for v in
                 ([.95,1.2,1.65],[.090,.080,.065],[.070,.050,.025]))


def protocol_preset(name,b0):
    f=field_key(b0); i=(1.5,3.,7.).index(f)
    base=Protocol(name=f"{name} {f:g}T")
    if name=="MP2RAGE":
        return replace(base,family="MP2RAGE",tr_ms=7.,te_ms=(3.,),flip_deg=(5.,4.,7.)[i],mp_flip2_deg=(5.,5.,6.)[i],mp_cycle_ms=(4500.,5000.,6000.)[i],mp_ti1_ms=(650.,700.,1000.)[i],mp_ti2_ms=(2200.,2500.,3200.)[i],rf_ms=.8,bandwidth_hz_px=800.,dummy_scans=2,readout="Monopolar",spoiling="Ideal transverse reset")
    if name=="ME-GRE":
        return replace(base,tr_ms=(36.,24.,20.)[i],te_ms=((12.,20.,28.),(10.,14.,18.),(5.,10.,15.))[i],
            flip_deg=(18.,15.,10.)[i])
    if name=="SWI":
        return replace(base,tr_ms=(50.,28.,28.)[i],te_ms=((8.,16.,24.,32.,40.),(5.,10.,15.,20.),(4.,8.,12.,16.))[i],flip_deg=(20.,15.,12.)[i],readout="Monopolar")
    if name=="QSM":
        return replace(base,tr_ms=(66.,50.,36.)[i],te_ms=((6.,14.,22.,30.,38.,46.,54.),(5.,12.,19.,26.,33.,40.),(4.,10.,16.,22.,28.))[i],
            flip_deg=(18.,12.,8.)[i],readout="Monopolar",bandwidth_hz_px=800.)
    if name=="T1 GRE":
        return replace(base,tr_ms=(18.,20.,24.)[i],te_ms=((4.,),(4.,),(4.,))[i],flip_deg=(24.,22.,18.)[i],readout="Monopolar",bandwidth_hz_px=800.)
    if name=="T2* GRE":
        return replace(base,tr_ms=(65.,50.,35.)[i],te_ms=((45.,),(32.,),(18.,))[i],flip_deg=(12.,10.,8.)[i],readout="Monopolar")
    slab=replace(base,matrix=(64,64,1),fov_mm=(220.,220.,4.),rf_ms=2.5,
        refocus_ms=5.,dummy_scans=2,spoiling="Gradient only",readout="Monopolar",flip_deg=90.,bandwidth_hz_px=600.)
    if name=="EPI":
        return replace(slab,family="EPI",readout="Bipolar",tr_ms=(1500.,1800.,2200.)[i],te_ms=((65.,),(55.,),(45.,))[i],
            flip_deg=(75.,70.,65.)[i],rf_ms=2.5,bandwidth_hz_px=2000.,epi_spacing_ms=(1.5,1.4,1.2)[i],dummy_scans=2)
    if name in ("Spin Echo","T1 Spin Echo","T2 Spin Echo","PD Spin Echo"):
        tr,te={"Spin Echo":((1000.,1300.,1800.),(30.,30.,25.)),
            "T1 Spin Echo":((450.,600.,850.),(12.,12.,15.)),
            "T2 Spin Echo":((3000.,4000.,5000.),(100.,90.,75.)),
            "PD Spin Echo":((2500.,3500.,4500.),(15.,15.,15.))}[name]
        return replace(slab,family="Spin Echo",tr_ms=tr[i],te_ms=(te[i],))
    raise ValueError(f"Unknown preset {name}")


def adapt_protocol(p,h,name,keep_geometry=True):
    """Select nearby field defaults, retaining geometry if compatible.
    Hardware and SAR calibration are separate from contrast defaults.
    """
    q=protocol_preset(name,h.b0_t)
    if keep_geometry and (q.family!="EPI" or p.is_2d) and (q.family!="MP2RAGE" or not p.is_2d):
        q=replace(q,matrix=p.matrix,fov_mm=p.fov_mm,center_mm=p.center_mm,orientation_deg=p.orientation_deg,averages=p.averages)
    # Derive a physically feasible RF duration from actual limits, not B0 alone.
    from .protocol import rf_estimate
    for _ in range(12):
        t=timing(q,h)
        errors=t["errors"]
        if not errors:return q
        if any("peak RF" in e or "exceeds peak B1" in e or "slice gradient exceeds" in e or "Slice-selection gradient exceeds" in e for e in errors):
            q=replace(q,rf_ms=min(20.,q.rf_ms*1.25),refocus_ms=min(20.,q.refocus_ms*1.25))
        elif any("Readout exceeds" in e for e in errors):
            q=replace(q,bandwidth_hz_px=max(10.,q.bandwidth_hz_px*.8))
        elif q.family=="EPI" and any("spacing" in e for e in errors):
            q=replace(q,epi_spacing_ms=q.epi_spacing_ms*1.25)
        elif any("TE" in e or "spacing" in e or "overlap" in e.lower() for e in errors):
            if q.family=="GRE" and len(q.te_ms)>1:q=replace(q,te_ms=tuple(x+2*(j+1) for j,x in enumerate(q.te_ms)))
            elif q.family=="EPI":q=replace(q,te_ms=(max(q.te_ms[0]+5,q.matrix[1]/2*q.epi_spacing_ms+10),))
            else:q=replace(q,te_ms=tuple(x+5 for x in q.te_ms))
        elif any("TR" in e for e in errors):q=replace(q,tr_ms=max(q.tr_ms+2,t["min_tr_ms"]+1))
        else:break
        q=replace(q,tr_ms=max(q.tr_ms,q.te_ms[-1]+5))
    return q
