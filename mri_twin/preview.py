"""CPU reference preview: ideal spoiled Cartesian GRE, quasi-static Rx fields.

Not a time-stepped Bloch, full-wave, or validated scanner model.
"""
from dataclasses import asdict,replace
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
from .planning_geometry import world_points, oriented_bounds, acquisition_affine
from scipy.special import ellipk, ellipe
from scipy.fft import fftn, ifftn, fftshift, ifftshift
from .geometry import Scanner
from .protocol import GAMMA_HZ_T, timing
from .field_model import maps_at, shim_fit
from .bloch import direct_encode, estimate_work
from .fast_bloch import encode_steady
from .pcfm_assist import AI_ENGINE, preview_protocol, preview_hardware


def loop_field(points,loop):
    """Circular filament magnetic vector field [T/A], exact magnetostatic solution."""
    n=np.array(loop.normal)
    r=np.asarray(points)-loop.center_m
    z=r@n
    radial=r-z[:,None]*n
    rho=np.linalg.norm(radial,axis=1)
    a=loop.radius_m
    mu0=4*np.pi*1e-7
    out=np.zeros_like(r,dtype=float)
    axis=rho<1e-10
    out[axis]=((mu0*a*a)/(2*(a*a+z[axis]**2)**1.5))[:,None]*n
    q=~axis
    R=rho[q]; Z=z[q]
    d=(a-R)**2+Z**2
    if np.any(d<1e-18):
        raise ValueError("Sample intersects ideal coil filament.")
    root=np.sqrt((a+R)**2+Z**2)
    m=np.clip(4*a*R/root**2,0,1-1e-15)
    K,E=ellipk(m),ellipe(m)
    bz=mu0/(2*np.pi*root)*(K+(a*a-R*R-Z*Z)/d*E)
    br=mu0*Z/(2*np.pi*R*root)*(-K+(a*a+R*R+Z*Z)/d*E)
    out[q]=bz[:,None]*n+br[:,None]*radial[q]/R[:,None]
    return out


def grid_axes(p):
    return [(np.arange(n)-n//2)*f/n+c for n,f,c in zip(p.matrix,p.fov_mm,p.center_mm)]


def resource_estimate(p,s,h=None):
    n=int(np.prod(p.matrix,dtype=np.int64))
    e=2 if p.family=="MP2RAGE" else len(p.te_ms); c=s.receive.channels
    # Raw, sensitivities, combined complex, magnitude, phase and tissue labels.
    disk=n*(8*c*(e+1)+16*e+1+4*4+3*4+1+(12 if getattr(s.phantom,"heterogeneous",False) else 4 if s.phantom.kind=="pd_volume" else 0))
    # Conservative working set estimate for one coil, one tissue FFT and one echo.
    ram=n*160+128*2**20
    if h is not None and h.simulation_engine in ("Bloch",AI_ENGINE):
        # Two complex readout kernels for bipolar GRE plus spin and coil arrays.
        ram+=h.bloch_chunk_spins*(16*p.matrix[0]+32*s.receive.channels+512+(8*p.matrix[1] if p.family=="EPI" else 0))
    if h is not None and h.simulation_engine in ("Bloch",AI_ENGINE) and h.bloch_encoding=="Steady-state FFT" and p.family in ("GRE","Spin Echo"):
        spins=estimate_work(p,h,s)["spin_upper"]
        fine=n*h.supersampling**(2 if p.is_2d else 3)
        ram+=spins*(160+24*e)+fine*48
    if p.family=="MP2RAGE":
        disk+=4*n
        if h is not None:
            spins=estimate_work(p,h,s)["spin_upper"]
            fine=n*h.supersampling**3
            # Compact spin coefficients, concatenation, coil geometry and FFT workspaces.
            ram+=spins*240+fine*48+n*64
    if getattr(s.phantom,"quantitative",False):disk+=12*n;ram+=24*n
    if p.parallel_mode!="Off":
        disk+=8*n*e*c
        ram+=8*n*c+160*2**20
    return disk,ram


def coverage_warning(p,s,h=None):
    """Warn about cropping in encoded dimensions. No wraparound simulation yet."""
    q=s.phantom
    if hasattr(q,"bounds_mm"):
        bounds=np.asarray(q.bounds_mm)
    else:
        center=np.asarray(q.center_m)*1000
        radius=q.radius_m*1000
        extent=np.array([.90,1.,.96])*radius if q.kind=="brain" else np.full(3,radius)
        bounds=np.column_stack((center-extent,center+extent))
    bounds=oriented_bounds(p,bounds)
    lo=np.asarray(p.center_mm)-np.asarray(p.fov_mm)/2
    hi=np.asarray(p.center_mm)+np.asarray(p.fov_mm)/2
    dims=2 if p.is_2d else 3
    axes=["XYZ"[i] for i in range(dims) if lo[i]>bounds[i,0]+1e-6 or hi[i]<bounds[i,1]-1e-6]
    if not axes:return ""
    behavior=("out-of-FOV spins are included; ideal Cartesian encoding can fold signal back (no anti-alias filters)."
        if h is not None and h.simulation_engine in ("Bloch",AI_ENGINE) and h.bloch_support=="Full phantom"
        else "tissue is cropped, not aliased/wrapped.")
    return "Phantom extends outside FOV ("+", ".join(axes)+"). Acquisition allowed: "+behavior


def validate_preview(p,h,s):
    t=timing(p,h)
    if p.family=="MP2RAGE" and (h.simulation_engine not in ("Bloch",AI_ENGINE) or h.bloch_encoding!="Steady-state FFT"):raise ValueError("MP2RAGE requires Bloch / Steady-state FFT.")
    if getattr(s.phantom,"quantitative",False) and h.simulation_engine not in ("Bloch",AI_ENGINE):raise ValueError("Quantitative relaxation maps require Bloch mode.")
    if p.family!="GRE" and h.simulation_engine not in ("Bloch",AI_ENGINE):raise ValueError("Spin Echo, EPI and MP2RAGE require the Bloch engine.")
    if p.parallel_mode!="Off" and h.kspace_fraction_pct!=100:raise ValueError("Parallel imaging requires 100% k-space support; truncation is a separate experiment.")
    if t["errors"]: raise ValueError("\n".join(t["errors"]))
    if not 0<=s.phantom.inner_radius_m<s.phantom.radius_m:
        raise ValueError("Inner sphere must be smaller than outer sphere.")
    t["coverage_warning"]=coverage_warning(p,s,h)
    if s.phantom.kind=="pd_volume" and h.nucleus!="1H":
        raise ValueError("PD-weighted proton image proxy is only supported for 1H, not 2H tracer imaging.")
    if h.bloch_encoding not in ("Direct","Steady-state FFT") or not 2<=h.bloch_readout_nodes<=65:
        raise ValueError("Invalid Bloch encoding settings.")
    if h.tissue_defaults not in ("Field-dependent","Fixed 3T"):raise ValueError("Invalid tissue defaults mode.")
    if h.simulation_engine not in ("Analytical","Bloch",AI_ENGINE) or h.bloch_decay not in ("Effective T2*","Intrinsic T2","Isochromats (T2*)") or h.bloch_support not in ("Prescribed FOV","Full phantom"):
        raise ValueError("Invalid simulation engine, decay model or support.")
    if not .1<=h.bloch_rf_step_us<=100 or not 0<=h.bloch_slice_extent<=15 or not 1<=h.bloch_isochromats<=64 or not 256<=h.bloch_chunk_spins<=65536:
        raise ValueError("Invalid Bloch integration settings.")
    if h.bloch_decay=="Isochromats (T2*)" and h.bloch_isochromats<3:
        raise ValueError("Use at least three isochromats for sampled T2* dephasing.")
    if h.supersampling not in (1,2,3,4) or not 2<=h.field_bins<=32:
        raise ValueError("Supersampling must be 1–4 and field bins 2–32.")
    if not 0<h.kspace_fraction_pct<=100 or h.noise_std<0 or h.b1_scale<=0 or h.d2_relative_concentration<0:
        raise ValueError("Invalid acquisition imperfections.")
    if h.shim_mode not in ("Off","First order","Second order") or h.apodization not in ("None","Hann") or h.fft_backend not in ("CPU","Auto","CUDA"):
        raise ValueError("Unsupported simulation option.")
    if p.is_2d and not any(p.orientation_deg) and abs(p.center_mm[2]-s.phantom.center_m[2]*1000)>s.phantom.radius_m*1000+p.fov_mm[2]/2:
        raise ValueError("Slice does not intersect phantom.")
    disk,ram=resource_estimate(p,s,h)
    free=shutil.disk_usage(tempfile.gettempdir()).free
    if disk+256*2**20>free:
        raise ValueError(f"Insufficient temporary disk space: need {disk/2**30:.2f} GiB plus reserve, {free/2**30:.2f} GiB free.")
    try:
        import psutil
        available=psutil.virtual_memory().available
        if ram>available*.85:
            raise ValueError(f"Estimated working RAM {ram/2**30:.2f} GiB exceeds available memory budget ({available*.85/2**30:.2f} GiB).")
    except ImportError:
        pass
    return t


class Acquisition(dict):
    """Owns temporary memory-mapped arrays; keep this object alive while using them."""
    def __init__(self):
        super().__init__()
        self._tmp=tempfile.TemporaryDirectory(prefix="mri_twin_")
    def allocate(self,key,shape,dtype):
        a=np.lib.format.open_memmap(Path(self._tmp.name)/(key+".npy"),mode="w+",dtype=dtype,shape=shape)
        self[key]=a
        return a
    def close(self):
        for a in self.values():
            if isinstance(a,np.memmap) and not a._mmap.closed:
                a.flush(); a._mmap.close()
        self.clear()
        self._tmp.cleanup()
    def __del__(self):
        try: self.close()
        except Exception: pass


def tissue_parameters(s,h):
    q=s.phantom
    df=h.uniform_b0_offset_hz-h.carrier_offset_hz
    tissues=[dict(label=1,name="water / CSF",pd=q.proton_density,t1_s=q.t1_s,
                  t2_s=q.t2_s,t2star_s=getattr(q,"t2star_s",q.t2_s),offset_hz=df)]
    if q.kind=="pd_volume":
        if q.heterogeneous:tissues[0].update(name="CSF",pd=1.,t1_s=4.,t2_s=2.,t2star_s=.5)
        else:tissues[0]["name"]="PD / voxelwise relaxation" if q.quantitative else "PD proxy / uniform relaxation"
    if q.inner_radius_m>0 or q.kind=="brain":
        tissues.append(dict(label=2,name="fat-like",pd=q.fat_proton_density,t1_s=q.fat_t1_s,
                      t2_s=q.fat_t2_s,t2star_s=q.fat_t2star_s,
                      offset_hz=df+q.fat_shift_ppm*1e-6*h.larmor_hz))
    if q.kind=="brain" or getattr(q,"heterogeneous",False):
        tissues.extend([dict(label=3,name="gray matter-like",pd=.82,t1_s=1.35,t2_s=.09,t2star_s=.055,offset_hz=df),
                        dict(label=4,name="white matter-like",pd=.70,t1_s=.85,t2_s=.075,t2star_s=.040,offset_hz=df)])
    if h.tissue_defaults=="Field-dependent" and h.nucleus=="1H":
        # Representative material values, not quantitative measurements.
        for tissue in tissues:
            label=tissue["label"]
            if label==2:
                tissue["t1_s"]*=float(np.interp(h.b0_t,[1.5,3.,7.],[.85,1.,1.4]))
                tissue["t2star_s"]*=float(np.interp(h.b0_t,[1.5,3.,7.],[1.4,1.,.55]))
                tissue["t2star_s"]=min(tissue["t2_s"],tissue["t2star_s"])
            elif label in (3,4):
                tissue["t1_s"]*=float(np.interp(h.b0_t,[1.5,3.,7.],[.77,1.,1.42]))
                tissue["t2_s"]*=float(np.interp(h.b0_t,[1.5,3.,7.],[1.12,1.,.82]))
                tissue["t2star_s"]*=float(np.interp(h.b0_t,[1.5,3.,7.],[1.45,1.,.52]))
                tissue["t2star_s"]=min(tissue["t2_s"],tissue["t2star_s"])
    if h.nucleus=="2H":
        # Relative aqueous deuterium signal only; not a metabolite spectrum.
        for tissue in tissues:
            tissue.update(pd=(0. if tissue["label"]==2 else tissue["pd"]*h.d2_relative_concentration),
                          t1_s=.350,t2_s=.030,t2star_s=.025,offset_hz=df)
    return tissues


def excitation(p,t,df,b1=1.):
    angle=np.deg2rad(p.flip_deg)*b1
    # Ideal top-hat slice profile for 2D; the sequence timing has a nominal
    # sinc pulse. Nonselective 3D uses the detuned rectangular rotation.
    detune=0. if p.is_2d else 2*np.pi*df*p.rf_ms*1e-3
    theta=np.hypot(angle,detune)
    safe=np.where(theta>0,theta,1.)
    ux,uz=angle/safe,detune/safe
    rzz=np.cos(theta)+uz**2*(1-np.cos(theta))
    mxy=ux*np.sin(theta)-1j*ux*uz*(1-np.cos(theta))
    e1=np.exp(-p.tr_ms*1e-3/t["t1_s"])
    mz=(1-e1)/(1-e1*rzz)*t["pd"]
    return mz*mxy


def tissue_signal(p,t,time_s):
    elapsed=np.asarray(time_s)-p.rf_ms*.5e-3
    df=t["offset_hz"]
    return excitation(p,t,df)*np.exp(-elapsed/t["t2star_s"]-2j*np.pi*df*elapsed)


def fft_engine(mode):
    if mode!="CPU":
        try:
            import cupy as cp
            if cp.cuda.runtime.getDeviceCount()<1:raise RuntimeError("No CUDA device.")
            cp.zeros(1).sum().get()
            def transform(a,inverse=False):
                x=cp.asarray(a)
                fn=cp.fft.ifftn if inverse else cp.fft.fftn
                y=cp.fft.fftshift(fn(cp.fft.ifftshift(x)))
                return cp.asnumpy(y).astype(np.complex64,copy=False)
            return transform,"CUDA (CuPy FFT)"
        except Exception as exc:
            if mode=="CUDA":raise ValueError(f"CUDA FFT unavailable: {exc}") from exc
    def transform(a,inverse=False):
        fn=ifftn if inverse else fftn
        return fftshift(fn(ifftshift(a))).astype(np.complex64,copy=False)
    return transform,"CPU (SciPy FFT)"


def occupancy(axes,p,s,sl,tissues,h,return_pd=False):
    """Subvoxel sample fractions including through-slice integration for Nz=1."""
    xyz=np.stack(np.meshgrid(axes[0],axes[1],axes[2][sl],indexing="ij"),axis=-1)
    k=h.supersampling
    offsets=(np.arange(k)+.5)/k-.5
    count=np.zeros((len(tissues),*xyz.shape[:-1]),np.float32)
    pd=np.zeros(xyz.shape[:-1],np.float32) if return_pd else None
    for dx in offsets:
        for dy in offsets:
            for dz in offsets:
                shift=np.asarray([dx,dy,dz])*p.voxel_mm
                points=world_points(p,xyz+shift)*1e-3
                if getattr(s.phantom,"heterogeneous",False):
                    f=s.phantom.fractions_at(points)
                    count+=np.moveaxis(f,-1,0)
                    if return_pd:pd+=f@np.array([1.,.82,.70],np.float32)
                    continue
                if return_pd:
                    values=s.phantom.pd_at(points)
                    pd+=values; labels=(values>0).astype(np.uint8)
                else:labels=s.phantom.tissue_labels(points)
                for j,t in enumerate(tissues):count[j]+=(labels==t["label"])
    count/=k**3
    return (xyz,count,pd/k**3) if return_pd else (xyz,count)


def acquire(p,h,s=None,progress=lambda x:None):
    from .parallel import sampling,grappa,acquisition_stats
    s=s or Scanner()
    requested=p;requested_samples=h.supersampling
    assisted=h.simulation_engine==AI_ENGINE
    if assisted:
        p=preview_protocol(p,h.ai_preview_matrix)
        h=preview_hardware(h)
        # Preview chooses accelerated encoding except EPI; requested physical
        # parameters are kept. Do not silently override an explicit Direct choice.
        # Full-resolution remains available by setting the matrix limit to zero.
    t=validate_preview(p,h,s)
    transform,backend=fft_engine(h.fft_backend)
    axes=grid_axes(p)
    shape=tuple(p.matrix); nc=s.receive.channels; ne=2 if p.family=="MP2RAGE" else len(p.te_ms)
    tissues=tissue_parameters(s,h)
    fit,shim_stats=shim_fit(p,h,s.phantom)
    out=Acquisition()
    try:
        labels=out.allocate("tissue_labels",shape,np.uint8)
        fractions=out.allocate("tissue_fractions",(len(tissues),*shape),np.float32)
        pd_map=out.allocate("relative_pd_map",shape,np.float32) if s.phantom.kind=="pd_volume" else None
        relaxation_maps=[out.allocate(key,shape,np.float32) for key in ("t1_map_s","t2_map_s","t2star_map_s")] if getattr(s.phantom,"quantitative",False) else []
        pre=out.allocate("b0_pre_hz",shape,np.float32)
        post=out.allocate("b0_post_hz",shape,np.float32)
        b1=out.allocate("b1_scale_map",shape,np.float32)
        slab=max(1,min(shape[2],262144//(shape[0]*shape[1])))
        fmin,fmax=np.inf,-np.inf
        for z in range(0,shape[2],slab):
            sl=slice(z,min(z+slab,shape[2]))
            if pd_map is None:xyz,count=occupancy(axes,p,s,sl,tissues,h)
            else:
                xyz,count,pd=occupancy(axes,p,s,sl,tissues,h,return_pd=True)
                pd_map[:,:,sl]=pd
            fractions[:,:,:,sl]=count
            total=count.sum(axis=0)
            if relaxation_maps:
                for dest,values in zip(relaxation_maps,s.phantom.relaxation_at(world_points(p,xyz)*1e-3)):dest[:,:,sl]=np.where(total>0,values,0)
            dom=np.asarray([t["label"] for t in tissues],np.uint8)[count.argmax(axis=0)]
            labels[:,:,sl]=np.where(total>0,dom,0)
            a,b,c=maps_at(world_points(p,xyz),h,fit)
            pre[:,:,sl]=a; post[:,:,sl]=b; b1[:,:,sl]=c
            if (total>0).any():
                fmin=min(fmin,float(b[total>0].min())); fmax=max(fmax,float(b[total>0].max()))
        if not np.isfinite(fmin):raise ValueError("No tissue sampled in nominal FOV; adjust slice position or resolution.")
        centers=np.linspace(fmin,fmax,h.field_bins) if fmax-fmin>1e-5 else np.array([fmin])
        freq_index=None if h.simulation_engine in ("Bloch",AI_ENGINE) or len(centers)==1 else np.clip((post-fmin)/(centers[1]-centers[0]),0,len(centers)-1)
        sens=out.allocate("receive_sensitivity",(nc,*shape),np.complex64)
        scale=0.
        for i,loop in enumerate(s.receive.loops()):
            for z in range(0,shape[2],slab):
                sl=slice(z,min(z+slab,shape[2]))
                xyz=world_points(p,np.stack(np.meshgrid(axes[0],axes[1],axes[2][sl],indexing="ij"),axis=-1))*1e-3
                mask=labels[:,:,sl]!=0
                r=xyz.reshape(-1,3)-np.asarray(loop.center_m)
                axial=r@np.asarray(loop.normal)
                radial=np.linalg.norm(r-axial[:,None]*np.asarray(loop.normal),axis=1)
                valid=np.hypot(radial-loop.radius_m,axial)>0.0012
                b=loop_field(xyz.reshape(-1,3)[valid],loop)
                values=np.zeros(len(r),np.complex64)
                values[valid]=(b[:,0]-1j*b[:,1])/2
                values=values.reshape(xyz.shape[:-1])
                sens[i,:,:,sl]=values
                if mask.any(): scale=max(scale,float(np.abs(values[mask]).max()))
            progress(int(30*(i+1)/nc))
        if scale<=0:raise ValueError("No nonzero receive field inside FOV.")
        denom=np.zeros(shape,np.float32)
        for c in range(nc):
            sens[c]/=scale; denom+=np.abs(sens[c])**2
        sens.flush()
        raw=out.allocate("kspace",(ne,nc,*shape),np.complex64)
        combined=out.allocate("complex_image",(ne,*shape),np.complex64)
        combined[:]=0
        adc_times=np.empty((ne,shape[0]),np.float64)
        polarity_list=[]
        for e,te in enumerate(p.te_ms):
            polarity=-1 if p.readout=="Bipolar" and e%2 else 1
            adc_times[e]=te*1e-3+polarity*(np.arange(shape[0])-shape[0]//2)*t["dwell_s"]
            polarity_list.append(polarity)
        if p.family=="MP2RAGE":
            adc_times[1]=adc_times[0];polarity_list=[1,1]
        if p.family=="EPI":
            # Primary echo axis is one image. Preserve the actual time and polarity of every ky line separately.
            line_times=np.empty((shape[1],shape[0]),np.float64)
            line_polarities=np.empty(shape[1],np.int8)
            for (start,_),(y,z,sign) in zip(t["adc"],t["adc_labels"]):
                index=np.arange(shape[0]) if sign>0 else np.arange(shape[0])[::-1]
                line_times[y]=start+(index+.5)*t["dwell_s"]-t["rf_center_s"]
                line_polarities[y]=sign
            adc_times[0]=line_times[shape[1]//2]; polarity_list=[int(line_polarities[shape[1]//2])]
            out["epi_adc_times_s"]=line_times; out["epi_line_polarity"]=line_polarities
        # Rectangular central support models retrospective finite k-space
        # truncation; apodization is reconstruction-only, not written to raw.
        masks=[]; windows=[]
        for n in shape:
            width=max(1,int(round(n*h.kspace_fraction_pct/100)))
            m=np.zeros(n,bool); start=n//2-width//2; m[start:start+width]=True; masks.append(m)
            windows.append(np.hanning(n).astype(np.float32) if h.apodization=="Hann" and n>2 else np.ones(n,np.float32))
        mask=masks[0][:,None,None]&masks[1][None,:,None]&masks[2][None,None,:]
        parallel_mask,_,acs=sampling(p)
        mask=mask&parallel_mask[None,:,:]
        out.allocate("acquired_mask",shape,np.uint8)[:]=mask
        if p.parallel_mode!="Off":out.allocate("acs_mask",shape,np.uint8)[:]=acs[None,:,:]
        window=windows[0][:,None,None]*windows[1][None,:,None]*windows[2][None,None,:]
        ghost=np.exp(1j*np.deg2rad(h.ghost_deg)/2*((-1.)**np.arange(shape[1]))).astype(np.complex64)
        rng=np.random.default_rng(h.seed)
        sigma=h.noise_std*np.sqrt(np.prod(shape)/p.averages)
        constant_b1=h.b1_x_pct==0
        bloch_meta=None
        if h.simulation_engine in ("Bloch",AI_ENGINE):
            if p.family=="MP2RAGE":
                from .mp2rage import encode_mp2rage
                bloch_meta=encode_mp2rage(raw,p,h,s,tissues,fit,scale,progress)
            elif h.bloch_encoding=="Steady-state FFT" and p.family in ("GRE","Spin Echo"):
                bloch_meta=encode_steady(raw,p,h,s,tissues,fit,scale,progress)
            else:bloch_meta=direct_encode(raw,p,h,s,tissues,fit,scale,progress)
            if assisted and "pcfm" not in bloch_meta:
                bloch_meta["pcfm"]=dict(status="physics-only fallback",detail="PCFM pilot supports steady-state GRE / Spin Echo only.",attempted=0,accepted=0,used_spin_echoes=0)
            backend=bloch_meta["backend"]
        for c in range(nc):
            if h.simulation_engine=="Analytical":
                raw[:,c]=0
                for j,tissue in enumerate(tissues):
                    density=fractions[j] if pd_map is None or getattr(s.phantom,"heterogeneous",False) else pd_map
                    if tissue["pd"]==0 or not np.any(density):continue
                    delta=tissue["offset_hz"]-h.uniform_b0_offset_hz
                    if freq_index is None:
                        # Uniform B0: one FFT per tissue/channel for all echoes.
                        freq=float(centers[0])+delta
                        ex=excitation(p,tissue,freq,h.b1_scale if constant_b1 else b1)
                        base=transform((sens[c]*density*ex).astype(np.complex64,copy=False))
                        for e in range(ne):
                            elapsed=adc_times[e]-p.rf_ms*.5e-3
                            decay=np.exp(-elapsed/tissue["t2star_s"]-2j*np.pi*freq*elapsed).astype(np.complex64)
                            raw[e,c]+=base*decay[:,None,None]
                        del base
                    else:
                        # Evaluate excitation and echo-centre phase at the actual
                        # voxel frequency. Bin interpolation is used ONLY during
                        # the short readout, avoiding artificial long-TE decay.
                        df=post+delta
                        ex=excitation(p,tissue,df,h.b1_scale if constant_b1 else b1)
                        source=(sens[c]*density*ex).astype(np.complex64,copy=False)
                        del ex
                        for e,te in enumerate(p.te_ms):
                            elapsed=adc_times[e]-p.rf_ms*.5e-3
                            center_elapsed=te*1e-3-p.rf_ms*.5e-3
                            src=source*np.exp(-2j*np.pi*df*center_elapsed).astype(np.complex64)
                            for k,center in enumerate(centers):
                                weight=np.maximum(0.,1-np.abs(freq_index-k))
                                freq=float(center)+delta
                                base=transform(src*weight)
                                decay=np.exp(-elapsed/tissue["t2star_s"]
                                    -2j*np.pi*freq*(adc_times[e]-te*1e-3)).astype(np.complex64)
                                raw[e,c]+=base*decay[:,None,None]
                                del base,weight
                            del src
                        del source,df
            for e in range(ne):
                k=raw[e,c]
                k*=ghost[None,:,None]
                if sigma:
                    k+=sigma*(rng.standard_normal(shape,dtype=np.float32)+1j*rng.standard_normal(shape,dtype=np.float32))
                k[~mask]=0
                if p.parallel_mode=="Off":
                    image=transform(k*window,inverse=True)
                    combined[e]+=np.conj(sens[c])*image
                    del image
            progress((90+int(9*(c+1)/nc)) if bloch_meta is not None else (30+int(60*(c+1)/nc)))
        grappa_info=[]
        if p.parallel_mode!="Off":
            filled=out.allocate("reconstructed_kspace",raw.shape,np.complex64)
            for e in range(ne):
                values,info=grappa(raw[e],p); filled[e]=values;grappa_info.append(info);del values
                for c in range(nc):
                    image=transform(filled[e,c]*window,inverse=True)
                    combined[e]+=np.conj(sens[c])*image
                progress(99)
        mag=out.allocate("magnitude",(ne,*shape),np.float32)
        phase=out.allocate("phase_rad",(ne,*shape),np.float32)
        for e in range(ne):
            np.divide(combined[e],denom,out=combined[e],where=denom>1e-12)
            combined[e][denom<=1e-12]=0
            mag[e]=np.abs(combined[e]); phase[e]=np.angle(combined[e])
        if p.family=="MP2RAGE":
            from .mp2rage import uniform_image
            out.allocate("mp2rage_uni",shape,np.float32)[:]=uniform_image(combined[0],combined[1])
            out["image_labels"]=np.array(["INV1","INV2"])
        affine=acquisition_affine(p)
        out.update(adc_time_from_rf_center_s=adc_times,readout_polarity=np.asarray(polarity_list),
            receive_scale_t_per_a=np.array(scale),affine_mm=affine,te_ms=np.repeat(p.te_ms,2) if p.family=="MP2RAGE" else np.asarray(p.te_ms),
            metadata=np.array(json.dumps({"protocol":asdict(p),"hardware":asdict(h),
            "phantom":s.phantom.metadata() if s.phantom.kind=="pd_volume" else asdict(s.phantom),
            "coverage_warning":t["coverage_warning"],"tissues":tissues,"shim":shim_stats,"fft_backend":backend,
            "frequency_bins_hz":centers.tolist() if bloch_meta is None else [],
            "engine":h.simulation_engine,"bloch":bloch_meta,
            "ai_assisted":(dict(requested_protocol=asdict(requested),preview_matrix=list(p.matrix),matrix_reduced=p.matrix!=requested.matrix,requested_supersampling=requested_samples,preview_supersampling=h.supersampling,**(bloch_meta.get("pcfm",{}) if bloch_meta else {})) if assisted else None),
            "parallel_imaging":dict(mode=p.parallel_mode,**acquisition_stats(p),calibration=grappa_info,
                sampling="actual selected TRs in direct Cartesian Bloch; steady-state/analytical FFT evaluated then masked"),
            "max_bin_step_readout_phase_rad":float(2*np.pi*(centers[1]-centers[0])*np.max(np.abs(adc_times-np.asarray(p.te_ms)[:,None]*1e-3))) if bloch_meta is None and len(centers)>1 else 0.,
            "slice_gradient_mt_m":t["slice_gradient_mt_m"],"rf_center_s":t["rf_center_s"],"rf_carrier_hz":t["rf_carrier_hz"],
            "model":(f"Bloch {p.family}; finite RF; explicit spin positions; "+bloch_meta["adc_generation"]+"; magnetostatic receive" if bloch_meta is not None else "ideal spoiled GRE; ideal 2D slab or nonselective 3D; empirical T2star; subvoxel tissue fractions; exact voxel echo-centre phase; frequency interpolation during readout; magnetostatic receive"),
            "array_axes":"echo,coil,x,y,z; image echo,x,y,z; centered FFT in acquisition-local axes; affine maps to scanner world; fractions tissue,x,y,z",
            "receive_map":"shared maximum within object; excluded within 1.2 mm of ideal filament; no loading",
            "phase":"Mplus=Mx+iMy; negative phase for positive frequency offset and positive gradients; v0.5 changed analytical offset convention",
            "noise":"complex Gaussian; std per real/imag component in image-equivalent single-coil arbitrary units",
            "truncation":"retrospective central Cartesian support; scan time unchanged; Hann reconstruction only",
            "maps":"voxel-centre B0/B1/Rx and nominal FOV tissue fractions, not excited-volume masks; direct encoding evaluates field and coil at spin positions",
            "d2":"relative aqueous tracer concentration only; no metabolic spectrum or absolute nuclear sensitivity"})))
        for a in out.values():
            if isinstance(a,np.memmap):a.flush()
        progress(100)
        return out
    except BaseException:
        out.close()
        raise


def save_result(path,result):
    np.savez(path,**result)
