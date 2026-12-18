"""Event-driven Cartesian GRE Bloch reference engine.

Spin vectors persist through all RF, gradient and ADC events. During RF we
integrate rotations and relaxation using midpoint Strang splitting. Outside RF
the longitudinal-field evolution is exact for piecewise linear gradients.
The receive convention is Mx+iMy, dM/dt=gamma M cross B, negative phase for
positive frequency offset, negative Fourier encoding. RF phase zero excites +x.
No gradient raster, coil EM, motion, exchange or diffusion yet.
"""
import numpy as np
from .planning_geometry import world_points, oriented_bounds
from .protocol import timing, rf_envelope
from .field_model import maps_at


class ScanCancelled(RuntimeError):
    pass


def gradient_integral(waves,times):
    """Integral of piecewise-linear gradient from TR start [T s/m]."""
    times=np.asarray(times,dtype=np.float64)
    result=np.zeros((*times.shape,3))
    for j,key in enumerate(("Gx","Gy","Gz")):
        for start,rise,fall,end,peak in waves[key]:
            up=rise-start; down=end-fall
            if up>0:
                x=np.clip(times-start,0,up)
                result[...,j]+=peak*x*x/(2*up)
            result[...,j]+=peak*np.clip(times-rise,0,fall-rise)
            if down>0:
                x=np.clip(times-fall,0,down)
                result[...,j]+=peak*(x-x*x/(2*down))
    return result


def line_order(p):
    from .parallel import ordered_lines
    return ordered_lines(p)


def rf_phase(index,p):
    return np.deg2rad((p.rf_spoiling_deg*index*(index+1)/2)%360) if p.spoiling=="RF + gradient" else 0.


def backend(mode):
    if mode!="CPU":
        try:
            import cupy as cp
            if cp.cuda.runtime.getDeviceCount()<1:raise RuntimeError("No CUDA device.")
            cp.zeros(1).sum().get()
            return cp,"CUDA (CuPy Bloch + direct ADC)"
        except Exception as exc:
            if mode=="CUDA":raise ValueError(f"CUDA unavailable: {exc}") from exc
    return np,"CPU (NumPy Bloch + direct ADC)"


def to_host(x,xp):
    return x if xp is np else xp.asnumpy(x)


def rf_operator_reference(df,b1,t1,t2,p,h,t,xp=np):
    """Affine RF propagator for unit equilibrium magnetization.

    RF phase=0 uses effective rotating B along -y. The rotation angle vector
    is (0,+2pi gamma B1 dt,-2pi df dt). Relaxation is split symmetrically.
    df includes the slice-select gradient during the RF pulse.
    """
    df=xp.asarray(df,dtype=xp.float32)
    b1=xp.asarray(b1,dtype=xp.float32)
    t1=xp.asarray(t1,dtype=xp.float32)
    t2=xp.asarray(t2,dtype=xp.float32)
    n=len(df)
    a=xp.broadcast_to(xp.eye(3,dtype=xp.float32),(n,3,3)).copy()
    b=xp.zeros((n,3),xp.float32)
    duration=p.rf_ms*1e-3
    steps=max(1,int(np.ceil(duration/(h.bloch_rf_step_us*1e-6))))
    dt=duration/steps
    x=(np.arange(steps)+.5)/steps-.5
    env=rf_envelope(p,x)
    # Same calibrated nominal B1 as the sequence and SAR calculation.
    # Midpoint quadrature converges to the programmed RF envelope area.
    amp=2*np.pi*h.gamma_hz_t*t["rf"]["b1_ut"]*1e-6*dt
    e1=xp.exp(-dt/(2*t1)); e2=xp.exp(-dt/(2*t2))
    d=xp.stack((e2,e2,e1),axis=1)
    recovery=xp.zeros((n,3),xp.float32); recovery[:,2]=1-e1
    uz0=-2*np.pi*df*dt
    for value in env:
        uy0=amp*float(value)*b1
        angle=xp.sqrt(uy0**2+uz0**2)
        safe=xp.where(angle>0,angle,1)
        uy,uz=uy0/safe,uz0/safe
        c=xp.cos(angle); sn=xp.sin(angle); v=1-c
        rot=xp.stack((c,-uz*sn,uy*sn,uz*sn,c+uy*uy*v,uy*uz*v,
                      -uy*sn,uy*uz*v,c+uz*uz*v),axis=1).reshape(n,3,3)
        a=d[:,:,None]*(rot@(d[:,:,None]*a))
        b=d*(rot@(d*b+recovery)[...,None])[...,0]+recovery
    return a,b,steps



def rf_operator(df,b1,t1,t2,p,h,t,xp=np):
    """Accelerated affine propagator, same midpoint Strang discretization.
    
    For a constant RF envelope every substep has identical affine coefficients.
    Compose that step by binary powering instead of repeating it N times.
    Shaped RF uses the reference integrator (or a fused CUDA kernel).
    """
    from .rf_accel import constant_operator, shaped_cuda_operator
    duration=p.rf_ms*1e-3
    steps=max(1,int(np.ceil(duration/(h.bloch_rf_step_us*1e-6))))
    env=rf_envelope(p,(np.arange(steps)+.5)/steps-.5)
    dt=duration/steps
    amp=2*np.pi*h.gamma_hz_t*t["rf"]["b1_ut"]*1e-6*dt
    if np.all(env==env[0]):
        a,b=constant_operator(df,b1,t1,t2,dt,amp*float(env[0]),steps,xp)
        return a,b,steps
    if xp is not np:
        result=shaped_cuda_operator(df,b1,t1,t2,dt,amp,env,xp)
        if result is not None:return (*result,steps)
    return rf_operator_reference(df,b1,t1,t2,p,h,t,xp)


def apply_rf(mxy,mz,a,b,phase,xp=np):
    """Rotate into pulse phase frame, apply affine RF, rotate back."""
    q=mxy*xp.asarray(np.exp(-1j*phase),dtype=xp.complex64)
    m=xp.stack((q.real,q.imag,mz),axis=1)
    m=(a@m[...,None])[...,0]+b
    return (m[:,0]+1j*m[:,1])*xp.asarray(np.exp(1j*phase),dtype=xp.complex64),m[:,2]


def free_evolution(mxy,mz,df,t1,t2,dt,gradient_cycles=0,xp=np):
    """Exact RF-off propagation for static df and integrated gradients."""
    mxy=mxy*xp.exp(-dt/t2-2j*np.pi*(df*dt+gradient_cycles))
    mz=1+(mz-1)*xp.exp(-dt/t1)
    return mxy,mz


def object_bounds(s):
    q=s.phantom
    if hasattr(q,"bounds_mm"):return np.asarray(q.bounds_mm,float)
    c=np.asarray(q.center_m)*1000
    ext=np.array([.90,1.,.96])*q.radius_m*1000 if q.kind=="brain" else np.full(3,q.radius_m*1000)
    return np.column_stack((c-ext,c+ext))


def sampling_axes(p,h,s):
    """Subvoxel centres, optionally extending encoded support beyond FOV."""
    bounds=oriented_bounds(p,object_bounds(s))
    result=[]
    k=h.supersampling
    for i,(n,f,c,d) in enumerate(zip(p.matrix,p.fov_mm,p.center_mm,p.voxel_mm)):
        # Centered FFT voxel conventions (even N contains scanner centre).
        step=d/k
        start=c-n//2*d-d/2+step/2
        if p.is_2d and i==2:
            if h.bloch_slice_extent:
                low=c-f*h.bloch_slice_extent/2; high=c+f*h.bloch_slice_extent/2
            else:low,high=bounds[i]
            first=int(np.ceil((low-start)/step-1e-9))
            last=int(np.floor((high-start)/step+1e-9))
        elif h.bloch_support=="Full phantom":
            # Use full object support, preserving the same sampling lattice.
            first=int(np.ceil((bounds[i,0]-start)/step-1e-9))
            last=int(np.floor((bounds[i,1]-start)/step+1e-9))
        else:
            first,last=0,n*k-1
        # Trim empty space around object, but keep edge samples within bounds.
        first=max(first,int(np.ceil((bounds[i,0]-start)/step-1e-9)))
        last=min(last,int(np.floor((bounds[i,1]-start)/step+1e-9)))
        result.append(start+np.arange(first,last+1,dtype=np.float64)*step)
    return result


def spin_chunk_size(h,s):
    iso=h.bloch_isochromats if h.bloch_decay=="Isochromats (T2*)" else 1
    pools=3 if getattr(s.phantom,"heterogeneous",False) else 1
    return max(1,h.bloch_chunk_spins//(iso*pools))


def estimate_work(p,h,s):
    axes=sampling_axes(p,h,s)
    iso=h.bloch_isochromats if h.bloch_decay=="Isochromats (T2*)" else 1
    upper=int(np.prod([len(a) for a in axes],dtype=np.int64))*iso*(3 if getattr(s.phantom,"heterogeneous",False) else 1)
    lines=p.shots_per_average*p.averages
    from .parallel import acquisition_stats
    adc=acquisition_stats(p)["acquired_lines"]*p.averages*p.matrix[0]*len(p.te_ms)
    return dict(spin_upper=upper,tr_count=lines+p.dummy_scans,adc_count=adc,
                spin_adc_upper=upper*adc,simulated_time_s=(lines+p.dummy_scans)*p.tr_ms/1000)


def spin_chunks(p,h,s,tissues,fit):
    """Sample actual spatial locations, not voxel-centre tissue averages."""
    axes=sampling_axes(p,h,s); shape=tuple(len(a) for a in axes)
    total=int(np.prod(shape,dtype=np.int64))
    if total==0:return
    iso=h.bloch_isochromats if h.bloch_decay=="Isochromats (T2*)" else 1
    chunk=spin_chunk_size(h,s)
    table={t["label"]:t for t in tissues}
    for first in range(0,total,chunk):
        flat=np.arange(first,min(total,first+chunk),dtype=np.int64)
        ind=np.unravel_index(flat,shape)
        xyz=np.column_stack([a[i] for a,i in zip(axes,ind)])
        mixed=getattr(s.phantom,"heterogeneous",False)
        if mixed:
            f=s.phantom.fractions_at(world_points(p,xyz)*1e-3)
            row,pool=np.nonzero(f>0)
            xyz=xyz[row]; labels=np.array([1,3,4],np.uint8)[pool]
            weights=f[row,pool]
        else:
            labels=s.phantom.tissue_labels(world_points(p,xyz)*1e-3)
            valid=labels>0
            xyz=xyz[valid]; labels=labels[valid]
            weights=1.
        if not len(labels):yield None;continue
        density=np.zeros(len(labels),np.float32)
        t1=np.ones(len(labels),np.float32); t2=t1.copy(); t2star=t1.copy()
        delta=np.zeros(len(labels),np.float32)
        for label,t in table.items():
            m=labels==label
            density[m]=t["pd"]
            t1[m]=t["t1_s"]; t2[m]=t["t2_s"]; t2star[m]=t["t2star_s"]
            delta[m]=t["offset_hz"]-h.uniform_b0_offset_hz
        if mixed:density*=weights
        elif s.phantom.kind=="pd_volume":
            density*=s.phantom.pd_at(world_points(p,xyz)*1e-3)
        if getattr(s.phantom,"quantitative",False):t1,t2,t2star=s.phantom.relaxation_at(world_points(p,xyz)*1e-3)
        valid=density>0
        xyz=xyz[valid]; density=density[valid]; t1=t1[valid]; t2=t2[valid]; t2star=t2star[valid]; delta=delta[valid]
        if not len(xyz):yield None;continue
        _,b0,b1=maps_at(world_points(p,xyz),h,fit)
        df=b0+delta
        density/=h.supersampling**3
        # For a Lorentzian offset distribution, exp(-2pi HWHM*t) gives
        # R2'=R2*-R2. Finite deterministic quantiles approximate that distribution.
        # Each isochromat has intrinsic T2; phase can refocus.
        if h.bloch_decay=="Isochromats (T2*)":
            widths=np.maximum(0,1/t2star-1/t2)/(2*np.pi)
            quantiles=np.tan(np.pi*((np.arange(iso)+.5)/iso-.5))
            df=(df[:,None]+widths[:,None]*quantiles).ravel()
            xyz=np.repeat(xyz,iso,axis=0); b1=np.repeat(b1,iso)
            t1=np.repeat(t1,iso); t2=np.repeat(t2,iso)
            density=np.repeat(density/iso,iso)
        elif h.bloch_decay=="Effective T2*":t2=t2star
        yield xyz,density,t1,t2,df,b1


def direct_encode(raw,p,h,s,tissues,fit,scale,progress=lambda x:None):
    """Integrate spins through actual repeated GRE TRs and sum each ADC sample.

    Spatial coordinates are relative to the FOV centre for encoding; this is
    an explicit receiver/gradient phase reference. Slice-select RF is centered
    there. Phase/partition moments are applied to each actual acquired line;
    the corresponding rewinds cancel these moments at the end of the TR.
    """
    if p.family!="GRE":
        from .sequence_bloch import encode_events
        return encode_events(raw,p,h,s,tissues,fit,scale,progress)
    from .preview import loop_field
    xp,device=backend(h.fft_backend)
    t=timing(p,h,ky_index=0,kz_index=0)
    nx,ny,nz=p.matrix; ne=len(p.te_ms); nc=s.receive.channels
    rf0=t["rf_start_s"]; rf1=rf0+t["rf_s"]; tr=p.tr_ms*1e-3
    gamma=h.gamma_hz_t
    rf_moment=gradient_integral(t["waves"],rf1)
    before_moment=gradient_integral(t["waves"],rf0)
    end_moment=gradient_integral(t["waves"],tr)-rf_moment
    dc_time=t["rf_center_s"]+np.asarray(p.te_ms)*1e-3
    dc_moment=gradient_integral(t["waves"],dc_time)-rf_moment
    signs=[-1 if p.readout=="Bipolar" and e%2 else 1 for e in range(ne)]
    read_g=t["readout_mt_m"]*1e-3
    dts={sign:sign*(np.arange(nx)-nx//2)*t["dwell_s"] for sign in set(signs)}
    lines=line_order(p)
    raw[:]=0
    axes=sampling_axes(p,h,s)
    iso=h.bloch_isochromats if h.bloch_decay=="Isochromats (T2*)" else 1
    chunk=spin_chunk_size(h,s)
    chunks=max(1,int(np.ceil(np.prod([len(a) for a in axes],dtype=np.int64)/chunk)))
    total_tr=p.dummy_scans+len(lines)*p.averages
    nspins=0; rf_steps=0
    for chunk_id,group in enumerate(spin_chunks(p,h,s,tissues,fit)):
        if group is None:
            progress(30+int(60*(chunk_id+1)/chunks));continue
        xyz,density,t1,t2,df,b1=group
        nspins+=len(xyz)
        # Actual coil field at each subvoxel spin. Keep singular wire exclusion
        # consistent with the displayed receive map.
        coil=np.zeros((len(xyz),nc),np.complex64)
        points=world_points(p,xyz)*.001
        for c,loop in enumerate(s.receive.loops()):
            r=points-np.asarray(loop.center_m)
            axial=r@np.asarray(loop.normal)
            radial=np.linalg.norm(r-axial[:,None]*np.asarray(loop.normal),axis=1)
            valid=np.hypot(radial-loop.radius_m,axial)>.0012
            b=loop_field(points[valid],loop)
            coil[valid,c]=(b[:,0]-1j*b[:,1])/(2*scale)*density[valid]
        r=xp.asarray((xyz-np.asarray(p.center_mm))*.001,dtype=xp.float32)
        df=xp.asarray(df,dtype=xp.float32); b1=xp.asarray(b1,dtype=xp.float32)
        t1=xp.asarray(t1,dtype=xp.float32); t2=xp.asarray(t2,dtype=xp.float32)
        coil=xp.asarray(coil).T.copy()
        a,b,rf_steps=rf_operator(df+gamma*t["slice_gradient_mt_m"]*.001*r[:,2],b1,t1,t2,p,h,t,xp)
        mxy=xp.zeros(len(r),xp.complex64); mz=xp.ones(len(r),xp.float32)
        ramp_phase=gamma*(r@xp.asarray(before_moment,dtype=xp.float32))
        end_phase=gamma*(r@xp.asarray(end_moment,dtype=xp.float32))
        # Static ADC kernels across readout; no FFT is used to generate raw data.
        kernels={}
        for sign,dt in dts.items():
            dt=xp.asarray(dt,dtype=xp.float32)
            freq=df+gamma*sign*read_g*r[:,0]
            kernels[sign]=xp.exp((-1/t2[:,None]-2j*np.pi*freq[:,None])*dt[None,:]).astype(xp.complex64)
        dc_factors=[]
        for e in range(ne):
            elapsed=float(dc_time[e]-rf1)
            spatial=gamma*(r@xp.asarray(dc_moment[e],dtype=xp.float32))
            dc_factors.append(xp.exp(-elapsed/t2-2j*np.pi*(df*elapsed+spatial)).astype(xp.complex64))
        # Free propagation factors outside RF are identical for every TR,
        # since actual phase-encoding and rewind moments cancel.
        before_xy=xp.exp(-rf0/t2-2j*np.pi*(df*rf0+ramp_phase)).astype(xp.complex64)
        before_z=xp.exp(-rf0/t1)
        after_xy=xp.exp(-(tr-rf1)/t2-2j*np.pi*(df*(tr-rf1)+end_phase)).astype(xp.complex64)
        after_z=xp.exp(-(tr-rf1)/t1)
        for n in range(total_tr):
            phase=rf_phase(n,p)
            mxy*=before_xy; mz=1+(mz-1)*before_z
            mxy,mz=apply_rf(mxy,mz,a,b,phase,xp)
            if n>=p.dummy_scans:
                y,z=lines[(n-p.dummy_scans)%len(lines)]
                ky=(y-ny//2)/(p.fov_mm[1]*.001)
                kz=(z-nz//2)/(p.fov_mm[2]*.001)
                encode=xp.exp(-2j*np.pi*(ky*r[:,1]+kz*r[:,2])).astype(xp.complex64)
                receiver=xp.asarray(np.exp(-1j*phase),dtype=xp.complex64)
                for e,sign in enumerate(signs):
                    m=mxy*dc_factors[e]*encode*receiver
                    signal=(coil*m[None,:])@kernels[sign]
                    raw[e,:,:,y,z]+=to_host(signal,xp)/p.averages
            mxy*=after_xy; mz=1+(mz-1)*after_z
            if p.spoiling=="Ideal transverse reset":mxy[:]=0
            # Progress callback checks cancellation even if displayed percent
            # does not change; no need to wait for a whole volume.
            progress(30+int(60*(chunk_id+(n+1)/total_tr)/chunks))
        del a,b,mxy,mz,coil,r,df,b1,t1,t2,kernels,dc_factors
    if not nspins:raise ValueError("No emitting spins in selected simulation support.")
    raw.flush()
    return dict(backend=device,spin_count=nspins,rf_steps=rf_steps,
        rf_step_actual_us=p.rf_ms*1000/rf_steps,rf_phase_deg=p.rf_spoiling_deg,
        dummy_scans=p.dummy_scans,spoiling=p.spoiling,phase_order=p.phase_order,
        decay=h.bloch_decay,isochromats=iso,slice_extent=h.bloch_slice_extent,
        support=h.bloch_support,simulated_time_s=estimate_work(p,h,s)["simulated_time_s"],
        adc_generation="direct complex receive sum at ADC times; exact gradient moments; no forward FFT",
        phase_convention="Mx+iMy; negative phase for positive frequency offset and positive gradient")
