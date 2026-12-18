"""Low-resolution, three-plane Bloch scout planning protocols."""
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from .protocol import Protocol,timing
from .planning_geometry import AXES

def scout_protocols(bounds,margin,h):
    bounds=np.asarray(bounds,float)
    c=bounds.mean(axis=1)
    f=np.maximum(5,np.ceil((np.ptp(bounds,axis=1)+2*margin)/5)*5)
    result=[]
    for axis in (0,2,1):
        u,v=AXES[axis]
        a,b=np.eye(3)[u],np.eye(3)[v]
        r=np.column_stack((a,b,np.cross(a,b)))
        angles=tuple(Rotation.from_matrix(r).as_euler("xyz",degrees=True))
        p=Protocol(name=f"{'XYZ'[axis]} scout",matrix=(64,64,1),
                   center_mm=tuple(c),fov_mm=(float(f[u]),float(f[v]),8.),
                   orientation_deg=angles,rf_ms=2.5,rf_shape="Hamming sinc",
                   flip_deg=15,tr_ms=45,te_ms=(9.,),bandwidth_hz_px=500,
                   readout="Monopolar",dummy_scans=0,spoiling="Ideal transverse reset")
        # Adapt modestly for scanner limits; don't change the scout orientation.
        for _ in range(10):
            t=timing(p,h)
            if not t["errors"]:break
            p=replace(p,rf_ms=p.rf_ms*1.25,te_ms=(p.te_ms[0]+3,),tr_ms=p.tr_ms+6,
                      bandwidth_hz_px=p.bandwidth_hz_px*.9)
        result.append((axis,p))
    return result

def scout_hardware(h):
    return replace(h,simulation_engine="Bloch",bloch_encoding="Steady-state FFT",
                   supersampling=1,bloch_readout_nodes=9,bloch_support="Prescribed FOV",
                   bloch_slice_extent=3,ghost_deg=0,noise_std=0,kspace_fraction_pct=100,
                   apodization="None")
