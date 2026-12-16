"""MP2RAGE periodic inversion cycle with finite GRE RF and partition-dependent encoding.
Ideal inversion efficiency and perfect transverse reset; no adiabatic waveform simulation.
"""
from dataclasses import replace
import numpy as np
from scipy.fft import fftn
from .protocol import gre_timing,rf_estimate
from .bloch import backend,to_host,rf_operator,apply_rf,spin_chunks
from .fast_bloch import lattice,readout_nodes

def mp_timing(p,h):
    from .protocol import validate_parameters
    validate_parameters(p)
    q=replace(p,family="GRE",readout="Monopolar")
    t=gre_timing(q,h)
    q2=replace(q,flip_deg=p.mp_flip2_deg)
    t2=gre_timing(q2,h)
    n=p.matrix[2]; k=n//2
    starts=[ti*.001-k*p.tr_ms*.001-t["rf_center_s"]-p.te_ms[0]*.001 for ti in (p.mp_ti1_ms,p.mp_ti2_ms)]
    length=n*p.tr_ms*.001
    errors=t["errors"]+t2["errors"]
    if starts[0]<p.mp_inversion_ms*.0005 or starts[1]<starts[0]+length or starts[1]+length>p.mp_cycle_ms*.001-p.mp_inversion_ms*.0005:
        errors.append("MP2RAGE trains overlap inversion or each other; increase TI/cycle or reduce partitions/kernel TR.")
    t.update(errors=list(dict.fromkeys(errors)),mp_starts_s=starts,mp_train_s=length,mp_cycle_s=p.mp_cycle_ms*.001)
    # Timeline shows one representative GRE kernel; inversion modeled by efficiency.
    t["rf"]["sar_w_kg"]=None # inversion RF energy is not modeled
    return t

def uniform_image(a,b):
    den=np.abs(a)**2+np.abs(b)**2
    return np.divide(np.real(a*np.conj(b)),den,out=np.zeros_like(den),where=den>1e-20)

def cycle_signal(p,h,group,xp):
    xyz,density,t1,t2,df,b1=group
    t=mp_timing(p,h); n=p.matrix[2]; dt=p.tr_ms*.001
    a1,a2=t["mp_starts_s"]; length=t["mp_train_s"]
    t1,t2,df,b1=[xp.asarray(x,dtype=xp.float32) for x in (t1,t2,df,b1)]
    ops=[]
    for flip in (p.flip_deg,p.mp_flip2_deg):
        q=replace(p,family="GRE",flip_deg=flip,readout="Monopolar")
        r=rf_estimate(q,h)
        a,b,_=rf_operator(df,b1,t1,t2,q,h,{"rf":r},xp)
        zero=xp.zeros(len(t1),xp.complex64)
        xy0,z0=apply_rf(zero,xp.zeros_like(t1),a,b,0.,xp)
        xy1,z1=apply_rf(zero,xp.ones_like(t1),a,b,0.,xp)
        e=xp.exp(-(dt-p.rf_ms*.001)/t1)
        ops.append(((z1-z0)*e,1+(z0-1)*e,xy1-xy0,xy0))
    def relax(z,delay):return 1+(z-1)*xp.exp(-delay/t1)
    def train(z,op,count):
        a,b,_,_=op
        # Stable recurrence, no division by near-zero 1-a.
        for _ in range(count):z=a*z+b
        return z
    def cycle(z):
        z=relax(-p.mp_inversion_efficiency*z,a1)
        z=train(z,ops[0],n);z=relax(z,a2-a1-length)
        z=train(z,ops[1],n);return relax(z,p.mp_cycle_ms*.001-a2-length)
    c=cycle(xp.zeros_like(t1));a=cycle(xp.ones_like(t1))-c
    mz=xp.clip(c/xp.maximum(1-a,1e-8),-1,1)
    mz=relax(-p.mp_inversion_efficiency*mz,a1)
    echo=xp.exp((-1/t2-2j*np.pi*df)*(p.te_ms[0]-.5*p.rf_ms)*.001)
    out=[]
    for i,op in enumerate(ops):
        if i:mz=relax(mz,a2-a1-length)
        aa,bb,xy,offset=op
        # One complex amplitude per partition and spin. Caller batches spins.
        block=[]
        for _ in range(n):
            block.append((xy*mz+offset)*echo);mz=aa*mz+bb
        out.append(to_host(xp.stack(block),xp))
    return np.stack(out)

def encode_mp2rage(raw,p,h,s,tissues,fit,scale,progress):
    from .preview import loop_field
    xp,device=backend(h.fft_backend)
    nx,ny,nz=p.matrix; nc=s.receive.channels; t=mp_timing(p,h)
    # Partition-dependent signal: transform each kz plane separately.
    # Bounded batches prevent allocating whole-object spin × partition arrays.
    raw[:]=0; count=0; max_bound=0.
    for j,group in enumerate(spin_chunks(p,h,s,tissues,fit)):
        if group is None:continue
        xyz,density,t1,t2,df,b1=group;count+=len(xyz)
        amplitudes=cycle_signal(p,h,group,xp)
        points=xyz*.001
        fine,flat,indices,phase=lattice(p,h.supersampling,xyz)
        rate=(-1/t2-2j*np.pi*df).astype(np.complex64)
        times=(np.arange(nx)-nx//2)*t["dwell_s"]
        nodes,bound=readout_nodes(times,rate,h.bloch_readout_nodes);max_bound=max(max_bound,bound)
        # Exact z phase; 2D FFT in x/y for each partition and temporal node.
        ixy=np.unravel_index(flat,fine)
        xyflat=np.ravel_multi_index(ixy[:2],fine[:2])
        for c,loop in enumerate(s.receive.loops()):
            d=points-np.asarray(loop.center_m); normal=np.asarray(loop.normal)
            zz=d@normal; rho=np.linalg.norm(d-zz[:,None]*normal,axis=1)
            valid=np.hypot(rho-loop.radius_m,zz)>.0012
            field=loop_field(points[valid],loop)
            coil=np.zeros(len(points),np.complex64)
            coil[valid]=(field[:,0]-1j*field[:,1])/(2*scale)*density[valid]
            for z in range(nz):
                zphase=np.exp(-2j*np.pi*(z-nz//2)*(xyz[:,2]-p.center_mm[2])/p.fov_mm[2])
                for e in range(2):
                    source=coil*amplitudes[e,z]*zphase
                    def at(k):
                        grid=np.zeros(np.prod(fine[:2]),np.complex64)
                        np.add.at(grid,xyflat,source*np.exp(rate*times[k]))
                        return fftn(grid.reshape(fine[:2]))[np.ix_(*indices[:2])]*phase[:,:,nz//2]
                    left=at(nodes[0])
                    if len(nodes)==1:raw[e,c,:,:,z]+=left
                    for a,b in zip(nodes[:-1],nodes[1:]):
                        right=at(b); sl=slice(a,b+1 if b==nodes[-1] else b)
                        w=((np.arange(sl.start,sl.stop)-a)/(b-a))[:,None]
                        raw[e,c,sl,:,z]+=left[sl]*(1-w)+right[sl]*w
                        left=right
                progress(50)
    if not count:raise ValueError("No emitting spins.")
    raw.flush()
    return dict(backend=device+" / MP2RAGE CPU FFT",spin_count=count,adc_generation="periodic inversion cycle; finite GRE RF; partition-specific transverse signal; ideal inversion efficiency and spoiling",family="MP2RAGE",ti_ms=[p.mp_ti1_ms,p.mp_ti2_ms],cycle_ms=p.mp_cycle_ms,readout_interpolation_bound=max_bound)
