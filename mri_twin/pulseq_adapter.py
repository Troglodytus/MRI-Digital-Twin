"""Pulseq raw-stream executor using PyPulseq's decoded event blocks.

Imported sequences use scanner isocentre coordinates (not shifted FOV).
RF/gradient/ADC units are Hz, Hz/m, seconds per Pulseq. Supports one Tx,
piecewise-linear gradients, complex RF envelopes, ADC and delays. Rejects
unsupported extensions, RF/ADC overlaps and invalid hardware timing.
Reconstruction of arbitrary trajectories is deliberately separate.
"""
from pathlib import Path
import json
import numpy as np
from dataclasses import asdict,replace
from .bloch import backend,to_host,spin_chunks,sampling_axes,spin_chunk_size
from .field_model import shim_fit


def read_pulseq(path,h):
    import pypulseq as pp
    system=pp.Opts(B0=h.b0_t,gamma=h.gamma_hz_t,max_grad=h.gradient_max_mt_m,
        grad_unit="mT/m",max_slew=h.slew_max_t_m_s,slew_unit="T/m/s")
    seq=pp.Sequence(system=system)
    seq.read(str(path))
    ok,errors=seq.check_timing()
    return seq,ok,[str(e) for e in errors]


def offsets(e,h):
    return (float(getattr(e,"freq_offset",0))+float(getattr(e,"freq_ppm",0))*h.larmor_hz*1e-6,
        float(getattr(e,"phase_offset",0))+float(getattr(e,"phase_ppm",0))*h.larmor_hz*1e-6)


def grad_points(g,duration):
    if g is None:return np.array([0.,duration]),np.zeros(2)
    d=float(g.delay)
    if g.type=="trap":
        t=d+np.array([0,g.rise_time,g.rise_time+g.flat_time,g.rise_time+g.flat_time+g.fall_time])
        a=np.array([0,g.amplitude,g.amplitude,0.])
    elif g.type=="grad":
        t=d+np.r_[0,np.asarray(g.tt),float(g.shape_dur)]
        a=np.r_[float(g.first),np.asarray(g.waveform),float(g.last)]
    else:raise ValueError(f"Unsupported gradient type {g.type}")
    if t[0]>0:t=np.r_[0.,t];a=np.r_[0.,a]
    if t[-1]<duration:t=np.r_[t,duration];a=np.r_[a,0.]
    keep=np.r_[np.diff(t)>1e-12,True]
    return t[keep],a[keep]


def compile_blocks(seq,h):
    blocks=[]; total=0.; samples=0; energy=0.
    for index in seq.block_events:
        b=seq.get_block(index)
        duration=float(b.block_duration)
        if duration<=0:raise ValueError(f"Block {index} has no positive duration.")
        for attr in ("trigger","soft_delay","rotation","rf_shim"):
            value=getattr(b,attr,None)
            if value is not None and (not isinstance(value,dict) or value):raise ValueError(f"Unsupported extension {attr} in block {index}.")
        # Fail closed for unknown extension chain; label-only metadata is allowed.
        ids=seq.block_events[index]
        if len(ids)>6 and ids[6] and not getattr(b,"label",None):
            raise ValueError(f"Unsupported extension chain in block {index}.")
        grads=[grad_points(getattr(b,k,None),duration) for k in ("gx","gy","gz")]
        for times,values in grads:
            if np.max(np.abs(values))>h.gamma_hz_t*h.gradient_max_mt_m*.001*(1+1e-5):
                raise ValueError(f"Block {index}: gradient amplitude exceeds configured limit.")
            if len(times)>1 and np.max(np.abs(np.diff(values)/np.diff(times)))>h.gamma_hz_t*h.slew_max_t_m_s*(1+1e-4):
                raise ValueError(f"Block {index}: gradient slew exceeds configured limit.")
        rf=getattr(b,"rf",None); adc=getattr(b,"adc",None)
        if rf is not None and adc is not None:raise ValueError("RF and ADC in same block are not yet supported.")
        pulse=None; acquisition=None
        if rf is not None:
            sig=np.asarray(rf.signal,dtype=np.complex128); times=np.asarray(rf.t,dtype=float)
            dur=float(rf.shape_dur); delay=float(rf.delay)
            if not len(sig) or len(sig)!=len(times) or dur<=0:raise ValueError("Invalid RF shape.")
            if delay+dur>duration+1e-9:raise ValueError("RF extends beyond block.")
            peak=np.max(np.abs(sig))/h.gamma_hz_t*1e6
            if peak>h.rf_max_ut*(1+1e-5):raise ValueError(f"Block {index}: RF peak {peak:.3g} µT exceeds limit.")
            edges=np.r_[0.,(times[:-1]+times[1:])/2,dur]
            if np.any(np.diff(edges)<=0):raise ValueError("Unsupported RF sample times.")
            freq,phase=offsets(rf,h)
            pulse=(delay,edges,sig,freq,phase)
            energy+=float(np.sum((np.abs(sig)/h.gamma_hz_t*1e6)**2*np.diff(edges)))
        if adc is not None:
            ts=float(adc.delay)+(np.arange(int(adc.num_samples))+.5)*float(adc.dwell)
            if len(ts)==0 or ts[-1]>duration+1e-9:raise ValueError("ADC extends beyond block.")
            freq,phase=offsets(adc,h)
            extra=getattr(adc,"phase_modulation",None)
            extra=np.asarray([] if extra is None else extra,float).ravel()
            if extra.size==1 and extra[0]==0:extra=np.empty(0)
            if extra.size not in (0,len(ts)):raise ValueError("Unsupported ADC phase modulation.")
            acquisition=(ts,freq,phase,extra,samples,float(adc.dwell))
            samples+=len(ts)
        blocks.append(dict(index=int(index),duration=duration,grads=grads,rf=pulse,adc=acquisition,start=total))
        total+=duration
    if not samples:raise ValueError("Pulseq sequence has no ADC samples.")
    return blocks,samples,total,energy


def integral(points,t):
    """Exact integral of linear interpolation, in cycles/m."""
    x,y=points; t=np.asarray(t,dtype=float)
    dx=np.diff(x); cum=np.r_[0.,np.cumsum(dx*(y[:-1]+y[1:])/2)]
    if len(x)==1:return np.zeros_like(t)
    j=np.clip(np.searchsorted(x,t,side="right")-1,0,len(x)-2)
    u=np.clip(t-x[j],0,dx[j])
    return cum[j]+y[j]*u+.5*(y[j+1]-y[j])/dx[j]*u*u


def moment(block,t):
    return np.stack([integral(g,t) for g in block["grads"]],axis=-1)


def rotate(mxy,mz,wx,wy,wz,dt,t1,t2,xp):
    """Strang relaxation + Rodrigues rotation; angular velocities rad/s."""
    e1=xp.exp(-dt/(2*t1));e2=xp.exp(-dt/(2*t2))
    x=mxy.real*e2;y=mxy.imag*e2;z=1+(mz-1)*e1
    angle=xp.sqrt(wx*wx+wy*wy+wz*wz)*dt
    norm=xp.where(angle>0,angle/dt,1.)
    a,b,c=wx/norm,wy/norm,wz/norm
    co=xp.cos(angle);si=xp.sin(angle);dot=a*x+b*y+c*z;v=1-co
    xx=x*co+(b*z-c*y)*si+a*dot*v
    yy=y*co+(c*x-a*z)*si+b*dot*v
    zz=z*co+(a*y-b*x)*si+c*dot*v
    return (xx+1j*yy)*e2,1+(zz-1)*e1


def simulate_pulseq(path,folder,p,h,s,progress=lambda n:None):
    from .preview import loop_field,tissue_parameters
    import shutil
    # Imported Pulseq defines scanner-coordinate gradients; native orientation
    # must not rotate the physical coordinates of this independent acquisition.
    p=replace(p,orientation_deg=(0.,0.,0.))
    if p.is_2d:
        # Use full physical object depth, not the native protocol's slice
        # extent, because the imported RF waveform determines excitation.
        h=replace(h,bloch_slice_extent=0,bloch_support="Full phantom")
    else:h=replace(h,bloch_support="Full phantom")
    seq,ok,errors=read_pulseq(path,h)
    if not ok:raise ValueError("Pulseq timing check failed: "+"; ".join(errors[:8]))
    blocks,ns,total,energy=compile_blocks(seq,h)
    folder=Path(folder)
    if folder.exists() and any(folder.iterdir()):raise ValueError("Choose an empty output folder.")
    folder.mkdir(parents=True,exist_ok=True)
    nc=s.receive.channels; need=ns*nc*8
    if shutil.disk_usage(folder).free<need+256*2**20:raise ValueError("Insufficient export disk space.")
    # Native geometry supplies numerical spin lattice only, not imported
    # timing, FOV prescription, dummy scans or reconstruction.
    if s.phantom.kind=="pd_volume" and h.nucleus!="1H":raise ValueError("PD proxy is H1 only.")
    tissues=tissue_parameters(s,h); fit,stats=shim_fit(p,h,s.phantom)
    xp,device=backend(h.fft_backend)
    raw=np.lib.format.open_memmap(folder/"raw_adc.npy",mode="w+",dtype=np.complex64,shape=(nc,ns))
    raw[:]=0
    axes=sampling_axes(p,h,s); iso=h.bloch_isochromats if h.bloch_decay=="Isochromats (T2*)" else 1
    chunks=max(1,int(np.ceil(np.prod([len(a) for a in axes])/spin_chunk_size(h,s))))
    count=0; scale=0.
    try:
        # Absolute quasi-static T/A weighting, normalized only at end.
        for batch,group in enumerate(spin_chunks(p,h,s,tissues,fit)):
            if group is None:continue
            xyz,density,t1,t2,df,b1=group; count+=len(xyz)
            points=xyz*.001
            coil=np.zeros((nc,len(xyz)),np.complex64)
            for c,loop in enumerate(s.receive.loops()):
                d=points-np.asarray(loop.center_m); normal=np.asarray(loop.normal)
                z=d@normal; rho=np.linalg.norm(d-z[:,None]*normal,axis=1)
                valid=np.hypot(rho-loop.radius_m,z)>.0012
                field=loop_field(points[valid],loop)
                receive=(field[:,0]-1j*field[:,1])/2
                if len(receive):scale=max(scale,float(np.abs(receive).max()))
                coil[c,valid]=receive*density[valid]
            coil=xp.asarray(coil); r=xp.asarray(points,dtype=xp.float32)
            df,t1,t2,b1=[xp.asarray(v,dtype=xp.float32) for v in (df,t1,t2,b1)]
            mxy=xp.zeros(len(r),xp.complex64);mz=xp.ones(len(r),xp.float32)
            for j,block in enumerate(blocks):
                dur=block["duration"]; cursor=0.
                def free(start,end):
                    dt=end-start
                    cyc=r@xp.asarray(moment(block,end)-moment(block,start),dtype=xp.float32)
                    return xp.exp(-dt/t2-2j*np.pi*(df*dt+cyc)).astype(xp.complex64),xp.exp(-dt/t1)
                if block["rf"] is not None:
                    delay,edges,sig,freq,phase=block["rf"]
                    xy,z=free(0.,delay);mxy*=xy;mz=1+(mz-1)*z
                    for a,b,value in zip(edges[:-1],edges[1:],sig):
                        steps=max(1,int(np.ceil((b-a)/(h.bloch_rf_step_us*1e-6))))
                        dt=(b-a)/steps
                        for q in range(steps):
                            left=delay+a+q*dt;right=left+dt;mid=(left+right)/2
                            g=(moment(block,right)-moment(block,left))/dt
                            # Pulseq RF phase and frequency offset relative to carrier.
                            v=value*np.exp(1j*phase-2j*np.pi*freq*(mid-delay))
                            wx=-2*np.pi*float(v.real)*b1;wy=-2*np.pi*float(v.imag)*b1
                            wz=-2*np.pi*(df+r@xp.asarray(g,dtype=xp.float32))
                            mxy,mz=rotate(mxy,mz,wx,wy,wz,dt,t1,t2,xp)
                    cursor=delay+edges[-1]
                if block["adc"] is not None:
                    ts,freq,phase,extra,first,dwell=block["adc"]
                    # Sample directly, without changing the state during ADC.
                    for k in range(0,len(ts),128):
                        times=ts[k:k+128]; dt=xp.asarray(times-cursor,dtype=xp.float32)
                        cyc=r@xp.asarray((moment(block,times)-moment(block,cursor)).T,dtype=xp.float32)
                        kernel=xp.exp(-dt[None,:]/t2[:,None]-2j*np.pi*(df[:,None]*dt[None,:]+cyc)).astype(xp.complex64)
                        demod=np.exp(2j*np.pi*freq*(times-ts[0]+dwell/2)-1j*(phase+(extra[k:k+len(times)] if extra.size else 0)))
                        signal=(coil*mxy[None,:])@kernel
                        raw[:,first+k:first+k+len(times)]+=to_host(signal,xp)*demod[None,:]
                xy,z=free(cursor,dur);mxy*=xy;mz=1+(mz-1)*z
                progress(int(98*(batch+(j+1)/len(blocks))/chunks))
        if not count or scale<=0:raise ValueError("No emitting spins or nonzero receive field.")
        raw/=scale
        if h.noise_std:
            rng=np.random.default_rng(h.seed)
            for j in range(0,ns,65536):
                sl=slice(j,min(j+65536,ns));sh=raw[:,sl].shape
                raw[:,sl]+=h.noise_std*np.sqrt(np.prod(p.matrix))*(rng.standard_normal(sh,dtype=np.float32)+1j*rng.standard_normal(sh,dtype=np.float32))
        raw.flush()
        times=np.concatenate([b["start"]+b["adc"][0] for b in blocks if b["adc"] is not None])
        np.save(folder/"adc_times_s.npy",times)
        # Advisory reference trajectory from Pulseq; spin dynamics used the actual
        # waveforms, not this trajectory. No implicit reconstruction.
        trajectory_error=None
        try:
            k=seq.calculate_kspace()[0]
            if np.asarray(k).shape[-1]==ns:np.save(folder/"pulseq_ktraj_adc_cycles_m.npy",k)
            else:trajectory_error="Trajectory length did not match ADC stream."
        except Exception as exc:trajectory_error=str(exc)
        meta=dict(source=str(Path(path).name),format="Pulseq",backend=device,spin_count=count,
            phantom=s.phantom.metadata() if s.phantom.kind=="pd_volume" else asdict(s.phantom),
            duration_s=total,adc_count=ns,axis_order="coil, chronological ADC sample",hardware=asdict(h),
            sampling_geometry=asdict(p),shim=stats,tissues=tissues,receive_scale_t_per_a=scale,
            rms_b1_ut=float(np.sqrt(energy/total)),sar_w_kg=(h.absorption_w_per_ut2*energy/total/h.absorbing_mass_kg if h.absorption_w_per_ut2 else None),
            trajectory_error=trajectory_error,phase="Mx+iMy; Pulseq RF complex axis; negative off-resonance/gradient phase",
            limitations="Single Tx; static spins; no generic reconstruction; native ghost/truncation/filter controls not applied; Pulseq receiver phase convention requires validation.")
        (folder/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
        shutil.copyfile(path,folder/"sequence.seq")
        progress(100)
        return folder
    finally:
        raw.flush();raw._mmap.close()
