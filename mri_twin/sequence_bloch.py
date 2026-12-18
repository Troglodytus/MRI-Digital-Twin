"""Event propagation for native spin echo and single-shot EPI.

Each RF interval uses the existing finite-pulse Bloch propagator. Free
intervals integrate gradients exactly; each actual ADC line sums spin signals.
"""
import numpy as np
from .planning_geometry import world_points
from .bloch import (backend,to_host,rf_operator,apply_rf,gradient_integral,
                    sampling_axes,spin_chunks,line_order,rf_phase,estimate_work,spin_chunk_size)
from .protocol import timing


def encode_events(raw,p,h,s,tissues,fit,scale,progress):
    from .preview import loop_field
    xp,device=backend(h.fft_backend)
    nx,ny,nz=p.matrix; nc=s.receive.channels
    t=timing(p,h,0,0)
    if t["errors"]:raise ValueError("; ".join(t["errors"]))
    tr=p.tr_ms*.001; gamma=h.gamma_hz_t
    rf=t["rf_events"]
    # SE uses zero phase-encoding baseline with a signed ky/kz phase
    # added after the refocusing pulse. Imaging rewinds cancel at TR end.
    # EPI uses a single compiled train with actual blip moments.
    adc=t["adc"]; labels=t["adc_labels"]
    order=line_order(p) if p.family=="Spin Echo" else [(0,0)]
    ntr=p.dummy_scans+len(order)*p.averages
    iso=h.bloch_isochromats if h.bloch_decay=="Isochromats (T2*)" else 1
    axes=sampling_axes(p,h,s)
    chunks=max(1,int(np.ceil(np.prod([len(a) for a in axes])/spin_chunk_size(h,s))))
    raw[:]=0; count=0; steps=[]
    def integral(at):return gradient_integral(t["waves"],at)
    for batch,group in enumerate(spin_chunks(p,h,s,tissues,fit)):
        if group is None:
            progress(30+int(60*(batch+1)/chunks));continue
        xyz,density,t1,t2,df,b1=group; count+=len(xyz)
        points=world_points(p,xyz)*.001
        coil=np.zeros((nc,len(xyz)),np.complex64)
        for c,loop in enumerate(s.receive.loops()):
            d=points-np.asarray(loop.center_m); normal=np.asarray(loop.normal)
            z=d@normal; rho=np.linalg.norm(d-z[:,None]*normal,axis=1)
            valid=np.hypot(rho-loop.radius_m,z)>.0012
            field=loop_field(points[valid],loop)
            coil[c,valid]=(field[:,0]-1j*field[:,1])/(2*scale)*density[valid]
        coil=xp.asarray(coil)
        r=xp.asarray((xyz-np.asarray(p.center_mm))*.001,dtype=xp.float32)
        df,t1,t2,b1=[xp.asarray(a,dtype=xp.float32) for a in (df,t1,t2,b1)]
        def factor(start,end):
            dt=end-start
            cycles=gamma*(r@xp.asarray(integral(end)-integral(start),dtype=xp.float32))
            return xp.exp(-dt/t2-2j*np.pi*(df*dt+cycles)).astype(xp.complex64),xp.exp(-dt/t1)
        ops=[]; prior=0.; steps=[]
        for q in rf:
            a,b,n=rf_operator(df+gamma*q["gradient"]*r[:,2],b1,t1,t2,q["protocol"],h,{"rf":q["rf"]},xp)
            ops.append((factor(prior,q["start"]),a,b,q["phase"]))
            steps.append(n); prior=q["start"]+q["duration"]
        end_factor=factor(prior,tr)
        # Reuse readout kernels for each polarity. DC factor includes actual
        # accumulated gradient area since the final RF pulse.
        kernels={}
        for sign in set(a[2] for a in labels):
            dt=xp.asarray(sign*(np.arange(nx)-nx//2)*t["dwell_s"],dtype=xp.float32)
            f=df+gamma*sign*t["readout_mt_m"]*.001*r[:,0]
            kernels[sign]=xp.exp((-1/t2[:,None]-2j*np.pi*f[:,None])*dt[None,:]).astype(xp.complex64)
        factors=[]
        for (start,end),(_,_,sign) in zip(adc,labels):
            idx=nx//2 if sign>0 else nx-1-nx//2
            dc=start+(idx+.5)*t["dwell_s"]
            factors.append(factor(prior,dc)[0])
        mxy=xp.zeros(len(r),xp.complex64); mz=xp.ones(len(r),xp.float32)
        for n in range(ntr):
            phase=rf_phase(n,p)
            for (xy,z),a,b,relative in ops:
                mxy*=xy; mz=1+(mz-1)*z
                mxy,mz=apply_rf(mxy,mz,a,b,phase+relative,xp)
            if n>=p.dummy_scans:
                y,z=order[(n-p.dummy_scans)%len(order)]
                receiver=xp.asarray(np.exp(-1j*phase),dtype=xp.complex64)
                if p.family=="Spin Echo":
                    ky=(y-ny//2)/(p.fov_mm[1]*.001); kz=(z-nz//2)/(p.fov_mm[2]*.001)
                    enc=xp.exp(-2j*np.pi*(ky*r[:,1]+kz*r[:,2])).astype(xp.complex64)
                    signal=(coil*(mxy*factors[0]*enc*receiver)[None,:])@kernels[1]
                    raw[0,:,:,y,z]+=to_host(signal,xp)/p.averages
                else:
                    for j,(y,z,sign) in enumerate(labels):
                        signal=(coil*(mxy*factors[j]*receiver)[None,:])@kernels[sign]
                        raw[0,:,:,y,z]+=to_host(signal,xp)/p.averages
                        if j%16==0:progress(30+int(60*(batch+n/ntr)/chunks))
            xy,z=end_factor; mxy*=xy; mz=1+(mz-1)*z
            if p.spoiling=="Ideal transverse reset":mxy[:]=0
            progress(30+int(60*(batch+(n+1)/ntr)/chunks))
    if not count:raise ValueError("No emitting spins.")
    raw.flush()
    return dict(backend=device,spin_count=count,rf_steps=steps,decay=h.bloch_decay,
        dummy_scans=p.dummy_scans,spoiling=p.spoiling,phase_order=p.phase_order,
        support=h.bloch_support,simulated_time_s=estimate_work(p,h,s)["simulated_time_s"],
        adc_generation="finite RF events and exact gradient integrals; direct receive sum",
        family=p.family)
