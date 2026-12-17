"""MP2RAGE periodic inversion cycle with finite GRE RF and partition-dependent encoding.
Ideal inversion efficiency and perfect transverse reset; no adiabatic waveform simulation.
"""
from dataclasses import replace
import numpy as np
from scipy.fft import fftn
from .protocol import gre_timing,rf_estimate
from .bloch import backend,to_host,rf_operator,apply_rf,spin_chunks,spin_chunk_size,sampling_axes
from .fast_bloch import lattice,readout_nodes
import math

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

def affine_power(a,b,n):
    """Apply a scalar affine recurrence n times, by binary composition."""
    mul=a*0+1; add=b*0
    while n:
        if n&1:
            add=a*add+b; mul=a*mul
        b=(a+1)*b; a=a*a; n//=2
    return mul,add


def cycle_coefficients(p,h,group,xp):
    """Compact coefficients of Mxy(j)=xy*Mz(j)+offset for both trains."""
    xyz,density,t1,t2,df,b1=group
    t=mp_timing(p,h); n=p.matrix[2]; dt=p.tr_ms*.001
    a1,a2=t["mp_starts_s"]; length=t["mp_train_s"]
    ht1,ht2,hdf,hb1=[np.asarray(x,dtype=np.float32) for x in (t1,t2,df,b1)]
    params=np.column_stack((hdf,hb1,ht1,ht2))
    unique,inverse=np.unique(params,axis=0,return_inverse=True)
    t1,t2,df,b1=[xp.asarray(x) for x in (ht1,ht2,hdf,hb1)]
    ids=xp.asarray(inverse)
    ops=[]
    for flip in (p.flip_deg,p.mp_flip2_deg):
        q=replace(p,family="GRE",flip_deg=flip,readout="Monopolar")
        r=rf_estimate(q,h)
        a,b,_=rf_operator(unique[:,0],unique[:,1],unique[:,2],unique[:,3],q,h,{"rf":r},xp)
        zero=xp.zeros(len(unique),xp.complex64)
        xy0,z0=apply_rf(zero,xp.zeros(len(unique),xp.float32),a,b,0.,xp)
        xy1,z1=apply_rf(zero,xp.ones(len(unique),xp.float32),a,b,0.,xp)
        e=xp.exp(-(dt-p.rf_ms*.001)/t1)
        ops.append(((z1-z0)[ids]*e,1+(z0[ids]-1)*e,(xy1-xy0)[ids],xy0[ids]))
    def relax(z,delay):return 1+(z-1)*xp.exp(-delay/t1)
    powers=[affine_power(op[0],op[1],n) for op in ops]
    def cycle(z):
        z=relax(-p.mp_inversion_efficiency*z,a1)
        z=powers[0][0]*z+powers[0][1]
        z=relax(z,a2-a1-length)
        z=powers[1][0]*z+powers[1][1]
        return relax(z,p.mp_cycle_ms*.001-a2-length)
    c=cycle(xp.zeros_like(t1));a=cycle(xp.ones_like(t1))-c
    mz=xp.clip(c/xp.maximum(1-a,1e-8),-1,1)
    mz=relax(-p.mp_inversion_efficiency*mz,a1)
    echo=xp.exp((-1/t2-2j*np.pi*df)*(p.te_ms[0]-.5*p.rf_ms)*.001)
    out=[]
    for i,(aa,bb,xy,offset) in enumerate(ops):
        if i:mz=relax(mz,a2-a1-length)
        out.append(tuple(to_host(x,xp) for x in (aa,bb,mz,xy*echo,offset*echo)))
        mz=powers[i][0]*mz+powers[i][1]
    return out


def partition_signal(coeff,j):
    a,b,z,xy,offset=coeff
    mul,add=affine_power(a,b,int(j))
    return xy*(mul*z+add)+offset


def cycle_signal(p,h,group,xp):
    """Reference full train array, useful for small numerical tests."""
    coeff=cycle_coefficients(p,h,group,xp)
    return np.stack([np.stack([partition_signal(c,j) for j in range(p.matrix[2])]) for c in coeff])


def partition_basis(n,coeff,tolerance=1e-5):
    """Global polynomial interpolation in the discrete partition index.

    For positive a<=1 the transient is C*a**j plus a constant. For m
    interpolation nodes the scalar remainder is bounded by
    |C|*|log(a)|**m*max_j(prod_i |j-node_i|)/m!.
    Use conservative maxima, and exact identity if this cannot be met.
    Tolerance is absolute complex magnetization per unit equilibrium spin,
    not relative image or k-space error. Exact nodes have zero model error.
    """
    if n==1:return np.array([0]),np.ones((1,1),np.float32),0.
    logmax=0.; coeffmax=0.
    for a,b,z,xy,_ in coeff:
        if not np.all(np.isfinite(a)) or np.any(a<=0) or np.any(a>1):
            return np.arange(n),np.eye(n,dtype=np.float32),0.
        # a=1 gives a linear recurrence, exactly represented for m>=2.
        mask=a<1
        if mask.any():
            logmax=max(logmax,float(np.max(-np.log(a[mask].astype(np.float64)))))
            coeffmax=max(coeffmax,float(np.max(np.abs(xy[mask])*(np.abs(z[mask])+np.abs(b[mask].astype(np.float64)/(1-a[mask].astype(np.float64)))))))
    x=np.arange(n,dtype=np.float64)
    for m in range(2,n):
        nodes=np.unique(np.rint((1-np.cos(np.linspace(0,np.pi,m)))*(n-1)/2).astype(int))
        if len(nodes)!=m:continue
        d=x[:,None]-nodes[None,:]
        # Log-domain remainder avoids overflow for large matrices.
        non=np.all(d!=0,axis=1)
        if logmax==0 or coeffmax==0 or not non.any():bound=0.
        else:
            logbound=math.log(coeffmax)+m*math.log(logmax)+float(np.max(np.sum(np.log(np.abs(d[non])),axis=1)))-math.lgamma(m+1)
            if logbound>math.log(tolerance):continue
            bound=math.exp(logbound)
        # Barycentric Lagrange weights on rounded Chebyshev nodes.
        nd=nodes[:,None]-nodes[None,:];np.fill_diagonal(nd,1)
        signs=np.prod(np.sign(nd),axis=1)
        logs=-np.log(np.abs(nd)).sum(axis=1)
        w=signs*np.exp(logs-logs.max())
        weights=np.zeros((n,m),np.float64)
        weights[non]=w/d[non];weights[non]/=weights[non].sum(axis=1,keepdims=True)
        weights[nodes,np.arange(m)]=1.
        if not np.isfinite(weights).all() or np.max(np.sum(np.abs(weights),axis=1))>20:continue
        return nodes,weights.astype(np.float32),bound
    return np.arange(n),np.eye(n,dtype=np.float32),0.


def encode_mp2rage(raw,p,h,s,tissues,fit,scale,progress):
    from .preview import loop_field
    xp,device=backend(h.fft_backend)
    nx,ny,nz=p.matrix; nc=s.receive.channels; t=mp_timing(p,h)
    axes=sampling_axes(p,h,s)
    chunks=max(1,int(np.ceil(np.prod([len(a) for a in axes],dtype=np.int64)/spin_chunk_size(h,s))))
    positions=[]; densities=[]; rates=[]; parts=[[],[]]
    # Collect only compact affine recurrence coefficients, not spins x partitions.
    for j,group in enumerate(spin_chunks(p,h,s,tissues,fit)):
        if group is not None:
            xyz,density,t1,t2,df,b1=group
            positions.append(xyz);densities.append(density)
            rates.append((-1/t2-2j*np.pi*df).astype(np.complex64))
            for e,c in enumerate(cycle_coefficients(p,h,group,xp)):parts[e].append(c)
        progress(30+int(20*(j+1)/chunks))
    if not positions:raise ValueError("No emitting spins.")
    xyz=np.concatenate(positions);density=np.concatenate(densities);rate=np.concatenate(rates)
    coeff=[tuple(np.concatenate([g[k] for g in groups]) for k in range(5)) for groups in parts]
    del positions,densities,rates,parts
    pn,weights,bound=partition_basis(nz,coeff)
    fine,flat,indices,phase=lattice(p,h.supersampling,xyz)
    # Exact common decay/frequency; interpolate only residual readout evolution.
    times=(np.arange(nx)-nx//2)*t["dwell_s"]
    ref=np.complex64((rate.real.max()+rate.real.min())/2+1j*(rate.imag.max()+rate.imag.min())/2)
    residual=rate-ref
    nodes,read_bound=readout_nodes(times,residual,h.bloch_readout_nodes)
    common=xp.asarray(np.exp(ref*times).astype(np.complex64))
    flat_device=xp.asarray(flat);phase_device=xp.asarray(phase)
    residual_device=xp.asarray(residual);ix=tuple(xp.asarray(i) for i in indices)
    size=int(np.prod(fine,dtype=np.int64));points=xyz*.001
    total=nc*2*len(pn)*len(nodes);done=0
    def advance():
        nonlocal done
        done+=1;progress(50+int(40*done/total))
    for c,loop in enumerate(s.receive.loops()):
        d=points-np.asarray(loop.center_m);normal=np.asarray(loop.normal)
        zz=d@normal;rho=np.linalg.norm(d-zz[:,None]*normal,axis=1)
        valid=np.hypot(rho-loop.radius_m,zz)>.0012
        field=loop_field(points[valid],loop)
        coil=np.zeros(len(points),np.complex64)
        coil[valid]=(field[:,0]-1j*field[:,1])/(2*scale)*density[valid]
        coil=xp.asarray(coil)
        for e in range(2):
            acc=xp.zeros((nx,ny,nz),xp.complex64)
            for k,j in enumerate(pn):
                source=coil*xp.asarray(partition_signal(coeff[e],j))
                weight=xp.asarray(weights[:,k])[None,None,:]
                def transform(node):
                    vals=source*xp.exp(residual_device*float(times[node]))
                    if xp is np:
                        grid=np.zeros(size,np.complex64)
                        np.add.at(grid,flat,vals)
                        spec=fftn(grid.reshape(fine),workers=-1)
                    else:
                        grid=(xp.bincount(flat_device,weights=vals.real,minlength=size)+1j*xp.bincount(flat_device,weights=vals.imag,minlength=size)).astype(xp.complex64)
                        spec=xp.fft.fftn(grid.reshape(fine))
                    out=spec[xp.ix_(*ix)]*phase_device
                    advance()
                    return out
                left=transform(nodes[0])
                if len(nodes)==1:acc+=left*weight*common[:,None,None]
                else:
                    for a,b in zip(nodes[:-1],nodes[1:]):
                        right=transform(b)
                        sl=slice(a,b+1 if b==nodes[-1] else b)
                        w=xp.asarray((np.arange(sl.start,sl.stop)-a)/(b-a),dtype=xp.float32)[:,None,None]
                        acc[sl]+=(left[sl]*(1-w)+right[sl]*w)*weight*common[sl,None,None]
                        left=right
                del left,source
                if len(nodes)>1:del right
            raw[e,c]=to_host(acc,xp)
            del acc
    raw.flush()
    return dict(backend="CPU (SciPy 3D FFT)" if xp is np else "CUDA (CuPy 3D FFT)",spin_count=len(xyz),
        adc_generation="periodic inversion cycle; finite GRE RF; bounded partition interpolation and 3D FFT; ideal inversion and spoiling",
        family="MP2RAGE",ti_ms=[p.mp_ti1_ms,p.mp_ti2_ms],cycle_ms=p.mp_cycle_ms,
        partition_nodes=pn.tolist(),partition_interpolation_bound=bound,readout_nodes=len(nodes),
        readout_interpolation_bound=read_bound,fft_transforms=total)
