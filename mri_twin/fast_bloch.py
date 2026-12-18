"""Accelerated finite-RF Bloch steady-state Cartesian encoder.

This explicitly assumes complete transverse reset between repetitions and
periodic longitudinal steady state. It is not a replacement for direct
transient or imperfect-spoiling simulation. RF is integrated at each spin;
readout relaxation/off-resonance is interpolated between temporal FFT nodes.
"""
import numpy as np
from .planning_geometry import world_points
from scipy.fft import fftn
from .bloch import (backend,to_host,rf_operator,apply_rf,gradient_integral,
                    spin_chunks,spin_chunk_size,sampling_axes)
from .protocol import timing
from .rf_accel import grouped_rf_operator
from .pcfm_assist import AI_ENGINE, PCFMAssist


def pulse_events(p,h,t):
    return t.get("rf_events",[dict(start=t["rf_start_s"],duration=t["rf_s"],
        gradient=t["slice_gradient_mt_m"]*.001,phase=0.,rf=t["rf"],protocol=p)])


def steady_state_spins(p,h,t,xyz,t1,t2,df,b1,xp=np):
    """Fixed point of the full affine RF/free-relaxation cycle with Mxy reset."""
    r_host=((xyz-np.asarray(p.center_mm))*.001).astype(np.float32)
    input_host=[np.asarray(x,dtype=np.float32) for x in (t1,t2,df,b1)]
    r=xp.asarray(r_host)
    t1,t2,df,b1=[xp.asarray(x) for x in input_host]
    gamma=h.gamma_hz_t; tr=p.tr_ms*.001
    def factor(start,end):
        dt=end-start
        area=gradient_integral(t["waves"],end)-gradient_integral(t["waves"],start)
        cyc=gamma*(r@xp.asarray(area,dtype=xp.float32))
        return xp.exp(-dt/t2-2j*np.pi*(df*dt+cyc)).astype(xp.complex64),xp.exp(-dt/t1)
    ops=[]; prior=0.; steps=[]
    for q in pulse_events(p,h,t):
        # Identical local RF parameters have identical affine propagators.
        # Exact grouping (no quantization) greatly reduces RF work in homogeneous fields.
        ht1,ht2,hdf,hb1=input_host
        params=np.column_stack(((hdf+gamma*q["gradient"]*r_host[:,2]).astype(np.float32),hb1,ht1,ht2))
        a,b,n=grouped_rf_operator(params,q["protocol"],h,{"rf":q["rf"]},xp)
        ops.append((factor(prior,q["start"]),a,b,q["phase"]))
        steps.append(n);prior=q["start"]+q["duration"]
    endxy,endz=factor(prior,tr)
    def propagate(mz):
        xy=xp.zeros(len(r),xp.complex64)
        for (f,z),a,b,phase in ops:
            xy*=f;mz=1+(mz-1)*z
            xy,mz=apply_rf(xy,mz,a,b,phase,xp)
        return xy,mz
    _,z0=propagate(xp.zeros(len(r),xp.float32))
    _,z1=propagate(xp.ones(len(r),xp.float32))
    c=1+(z0-1)*endz
    a=(z1-z0)*endz
    # Unit equilibrium magnetization, stable scalar affine fixed point.
    mz=xp.clip(c/xp.maximum(1-a,1e-8),-1,1)
    xy,_=propagate(mz)
    dc=t["rf_center_s"]+np.asarray(p.te_ms)*.001
    echo=xp.stack([xy*factor(prior,float(time))[0] for time in dc],axis=0)
    return to_host(echo,xp),steps


def lattice(p,k,xyz):
    """Periodic fine Cartesian lattice, with exact subvoxel origin phase."""
    n=np.asarray(p.matrix,dtype=int); d=np.asarray(p.voxel_mm)
    step=d/k; start=np.asarray(p.center_mm)-n//2*d-d/2+step/2
    fine=n*k
    ind=np.rint((xyz-start)/step).astype(np.int64)
    if p.is_2d:fine[2]=1;ind[:,2]=0
    coords=(xyz-start)/step
    if np.max(np.abs(coords[:,:2 if p.is_2d else 3]-np.rint(coords[:,:2 if p.is_2d else 3])))>1e-4:
        raise ValueError("Spin lattice is not aligned with FFT encoding.")
    ind%=fine
    flat=np.ravel_multi_index(ind.T,tuple(fine))
    bins=[np.arange(m)-m//2 for m in n]
    indices=[x%f for x,f in zip(bins,fine)]
    phase=[np.exp(-2j*np.pi*x*(o-c)/f).astype(np.complex64)
           for x,o,c,f in zip(bins,start,p.center_mm,p.fov_mm)]
    phase=phase[0][:,None,None]*phase[1][None,:,None]*phase[2][None,None,:]
    return tuple(fine),flat,indices,phase


def readout_nodes(times,rate,max_nodes):
    """Piecewise-linear interpolation on actual sample times, including endpoints."""
    n=len(times)
    if np.max(np.abs(rate))<1e-7:return np.array([0]),0.
    # target <=0.35 rad-equivalent complex exponent step where possible.
    required=int(np.ceil(np.max(np.abs(rate))*np.ptp(times)/.35))+1
    m=min(n,max_nodes,max(2,required))
    nodes=np.unique(np.rint(np.linspace(0,n-1,m)).astype(int))
    if len(nodes)==n:return nodes,0.
    # Error bound for linear interpolation of exp(rate*t), relative to
    # maximum endpoint magnitude; conservative for complex rates.
    error=float((np.max(np.abs(rate))*np.max(np.abs(np.diff(times[nodes]))))**2/8)
    return nodes,error


def encode_steady(raw,p,h,s,tissues,fit,scale,progress):
    from .preview import loop_field
    xp,device=backend(h.fft_backend)
    t=timing(p,h,0,0)
    if p.family not in ("GRE","Spin Echo"):raise ValueError("Steady-state FFT supports GRE and spin echo only.")
    if t["errors"]:raise ValueError("; ".join(t["errors"]))
    axes=sampling_axes(p,h,s)
    chunks=max(1,int(np.ceil(np.prod([len(a) for a in axes],dtype=np.int64)/spin_chunk_size(h,s))))
    positions=[]; densities=[]; rates=[]; amplitudes=[]; steps=[]
    assist=PCFMAssist(h) if h.simulation_engine==AI_ENGINE else None
    last_rf=max(q["start"]+q["duration"] for q in pulse_events(p,h,t))
    elapsed=t["rf_center_s"]+np.asarray(p.te_ms)*.001-last_rf
    for j,group in enumerate(spin_chunks(p,h,s,tissues,fit)):
        if group is not None:
            xyz,density,t1,t2,df,b1=group
            echo,steps=steady_state_spins(p,h,t,xyz,t1,t2,df,b1,xp)
            if assist is not None:echo=assist.apply(echo,t2,df,elapsed)
            positions.append(xyz);densities.append(density)
            rates.append((-1/t2-2j*np.pi*df).astype(np.complex64))
            amplitudes.append(echo.astype(np.complex64))
        progress(30+int(20*(j+1)/chunks))
    if not positions:raise ValueError("No emitting spins in selected simulation support.")
    xyz=np.concatenate(positions); density=np.concatenate(densities)
    rate=np.concatenate(rates); echo=np.concatenate(amplitudes,axis=1)
    del positions,densities,rates,amplitudes
    fine,flat,indices,phase=lattice(p,h.supersampling,xyz)
    nx,ny,nz=p.matrix; nc=s.receive.channels
    # Common complex frequency/decay factor evaluated exactly at each ADC.
    ref=np.complex64((rate.real.max()+rate.real.min())/2+1j*(rate.imag.max()+rate.imag.min())/2)
    residual=rate-ref
    signs=[-1 if p.family=="GRE" and p.readout=="Bipolar" and e%2 else 1 for e in range(len(p.te_ms))]
    ts={sign:sign*(np.arange(nx)-nx//2)*t["dwell_s"] for sign in set(signs)}
    nodes={sign:readout_nodes(times,residual,h.bloch_readout_nodes) for sign,times in ts.items()}
    max_error=max(v[1] for v in nodes.values())
    shape=int(np.prod(fine,dtype=np.int64))
    flat_device=xp.asarray(flat); phase_device=xp.asarray(phase)
    residual_device=xp.asarray(residual)
    ix=tuple(xp.asarray(i) for i in indices)
    points=world_points(p,xyz)*.001
    for c,loop in enumerate(s.receive.loops()):
        d=points-np.asarray(loop.center_m); normal=np.asarray(loop.normal)
        z=d@normal; rho=np.linalg.norm(d-z[:,None]*normal,axis=1)
        valid=np.hypot(rho-loop.radius_m,z)>.0012
        field=loop_field(points[valid],loop)
        coil=np.zeros(len(points),np.complex64)
        coil[valid]=(field[:,0]-1j*field[:,1])/(2*scale)*density[valid]
        coil=xp.asarray(coil)
        for e,sign in enumerate(signs):
            times=ts[sign]; nn,_=nodes[sign]
            source=coil*xp.asarray(echo[e])
            def transform(j):
                values=source*xp.exp(residual_device*float(times[j]))
                if xp is np:
                    grid=np.zeros(shape,np.complex64)
                    np.add.at(grid,flat,values)
                    k=fftn(grid.reshape(fine),workers=-1)
                else:
                    # Scatter real and imaginary parts separately; repeated
                    # tissue pools/isochromats contribute to the same location.
                    grid=(xp.bincount(flat_device,weights=values.real,minlength=shape)+
                          1j*xp.bincount(flat_device,weights=values.imag,minlength=shape)).astype(xp.complex64)
                    k=xp.fft.fftn(grid.reshape(fine))
                return k[xp.ix_(*ix)]*phase_device
            if len(nn)==1:
                k=transform(nn[0])
                raw[e,c]=to_host(k*xp.asarray(np.exp(ref*times).astype(np.complex64))[:,None,None],xp)
            else:
                # Interpolate only the acquired kx plane at each ADC time.
                left=transform(nn[0])
                for a,b in zip(nn[:-1],nn[1:]):
                    right=transform(b)
                    sl=slice(a,b+1 if b==nn[-1] else b)
                    w=xp.asarray((np.arange(sl.start,sl.stop)-a)/(b-a),dtype=xp.float32)[:,None,None]
                    block=(left[sl]*(1-w)+right[sl]*w)*xp.asarray(np.exp(ref*times[sl]).astype(np.complex64))[:,None,None]
                    raw[e,c,sl]=to_host(block,xp)
                    left=right
                    progress(50+int(40*(c+(e+1)/len(signs))/nc))
            progress(50+int(40*(c+(e+1)/len(signs))/nc))
    raw.flush()
    return dict(backend=device.replace("direct ADC","steady-state FFT"),spin_count=len(xyz),
        rf_steps=steps,decay=h.bloch_decay,support=h.bloch_support,
        family=p.family,adc_generation="finite RF Bloch fixed point; ideal transverse reset; fine-grid FFT with readout interpolation",
        steady_state=True,dummy_scans_simulated=False,spoiling_simulated="Ideal transverse reset",
        readout_nodes={str(k):len(v[0]) for k,v in nodes.items()},
        readout_interpolation_bound=max_error,
        phase_convention="Mx+iMy; negative frequency and gradient phase",
        **({"pcfm":assist.metadata()} if assist is not None else {}))
