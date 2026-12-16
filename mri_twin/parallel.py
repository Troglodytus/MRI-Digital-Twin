"""Cartesian parallel imaging with embedded ACS and local multi-coil GRAPPA.

CAIPI is a staggered 3D ky/kz sampling lattice, not SMS CAIPI. Calibration
uses only the acquired central ACS rectangle. Each missing lattice class
has its own complex ridge-regression kernel; acquired samples are retained.
"""
import numpy as np
from math import gcd


def sampling(p):
    _,ny,nz=p.matrix
    y=np.arange(ny)-ny//2; z=np.arange(nz)-nz//2
    ry,rz=p.accel_y,p.accel_z
    shift=p.caipi_shift if p.parallel_mode=="CAIPIRINHA" else 0
    if p.parallel_mode=="Off":
        return np.ones((ny,nz),bool),np.ones((ny,nz),bool),np.zeros((ny,nz),bool)
    lattice=(z[None,:]%rz==0)&((y[:,None]-(z[None,:]//rz)*shift)%ry==0)
    acs=np.zeros((ny,nz),bool)
    ay=min(ny,p.acs_y);az=min(nz,p.acs_z)
    acs[ny//2-ay//2:ny//2-ay//2+ay,nz//2-az//2:nz//2-az//2+az]=True
    return lattice|acs,lattice,acs


def validate_parallel(p):
    if len(p.matrix)!=3 or any(type(n) is not int or n<1 for n in p.matrix):raise ValueError("Invalid acquisition matrix.")
    if any(type(x) is not int for x in (p.accel_y,p.accel_z,p.caipi_shift,p.acs_y,p.acs_z)):raise ValueError("Acceleration and ACS settings must be integers.")
    if p.parallel_mode not in ("Off","GRAPPA","CAIPIRINHA"):raise ValueError("Invalid parallel imaging mode.")
    if not 1<=p.accel_y<=8 or not 1<=p.accel_z<=4 or not 0<=p.caipi_shift<=7 or p.acs_y<1 or p.acs_z<1:
        raise ValueError("Invalid acceleration or ACS dimensions.")
    if not 0<p.grappa_lambda<=1:raise ValueError("GRAPPA regularization must be >0 and <=1.")
    if p.parallel_mode=="Off":return
    if p.family=="EPI":raise ValueError("Parallel EPI needs a different blip/timing compiler; use fully sampled EPI.")
    if p.accel_y>p.matrix[1] or p.accel_z>p.matrix[2]:raise ValueError("Acceleration exceeds matrix.")
    if p.parallel_mode=="CAIPIRINHA" and (p.is_2d or p.accel_y<2 or not 0<p.caipi_shift<p.accel_y):
        raise ValueError("3D CAIPIRINHA requires Nz>1, Ry>=2 and 0<shift<Ry.")
    if p.parallel_mode=="GRAPPA" and p.accel_y*p.accel_z==1:raise ValueError("Select an acceleration factor >1.")
    if p.acs_y<min(p.matrix[1],max(8,2*p.accel_y+1)) or p.acs_z<min(p.matrix[2],max(1,2*p.accel_z+1)):
        raise ValueError("ACS too small for stable calibration; increase central ACS dimensions.")


def acquisition_stats(p):
    acquired,_,acs=sampling(p)
    lines=int(acquired.sum()); full=acquired.size
    shots=1 if p.family=="EPI" else p.matrix[1] if p.family=="MP2RAGE" else lines
    return dict(acquired_lines=lines,total_lines=full,acs_lines=int(acs.sum()),
        effective_acceleration=full/lines,shots_per_average=shots,
        nominal_scan_time_s=(shots*p.averages+p.dummy_scans)*(p.mp_cycle_ms if p.family=="MP2RAGE" else p.tr_ms)*.001)


def ordered_lines(p):
    mask,_,_=sampling(p)
    lines=[(y,z) for z in range(mask.shape[1]) for y in range(mask.shape[0]) if mask[y,z]]
    if p.phase_order=="Centric":
        lines.sort(key=lambda a:((a[0]-mask.shape[0]//2)**2+(a[1]-mask.shape[1]//2)**2,a[1],a[0]))
    return lines


def grappa(raw,p):
    """raw [coil,x,y,z]; return filled k-space and calibration diagnostics.
    Zero-padded outside matrix edges (never use inferred samples as sources).
    """
    acquired,lattice,acs=sampling(p)
    filled=np.array(raw,copy=True)
    if acquired.all():return filled,dict(kernels=0,filled_lines=0,calibration_rows_min=0)
    nc,nx,ny,nz=raw.shape
    ry,rz=p.accel_y,p.accel_z
    sh=p.caipi_shift if p.parallel_mode=="CAIPIRINHA" else 0
    period=rz*(ry//gcd(ry,sh)) if sh else rz
    missing=np.argwhere(~acquired)
    classes={}
    for y,z in missing:
        key=((int(y)-ny//2)%ry,(int(z)-nz//2)%period)
        classes.setdefault(key,[]).append((y,z))
    ay,az=np.where(acs); ylo,yhi=int(ay.min()),int(ay.max())+1;zlo,zhi=int(az.min()),int(az.max())+1
    # Keep kernel compact and fit all echoes separately. Readout offsets
    # [-1,0,1] and up to four nearest acquired phase/partition neighbors.
    data=np.moveaxis(np.asarray(raw),0,-1)
    minrows=None; worst=0.
    for (cy,cz),targets in classes.items():
        candidates=[]
        for dz in range(-min(2*period,nz-1),min(2*period,nz-1)+1):
            for dy in range(-min(2*ry,ny-1),min(2*ry,ny-1)+1):
                yy,zz=cy+dy,cz+dz
                if zz%rz==0 and (yy-(zz//rz)*sh)%ry==0:
                    candidates.append((dy,dz))
        candidates.sort(key=lambda v:(v[0]**2+v[1]**2,abs(v[1]),v[0],v[1]))
        neighbors=candidates[:4]
        # If ACS is narrow, shrink the kernel rather than train outside ACS.
        while neighbors:
            offsets=[(dx,dy,dz) for dy,dz in neighbors for dx in (-1,0,1)]
            yl=max(ylo,ylo-min(o[1] for o in offsets));yh=min(yhi,yhi-max(o[1] for o in offsets))
            zl=max(zlo,zlo-min(o[2] for o in offsets));zh=min(zhi,zhi-max(o[2] for o in offsets))
            rows=(nx-2)*max(0,yh-yl)*max(0,zh-zl)
            if rows>=max(8,nc):break
            neighbors.pop()
        if not neighbors:raise ValueError("Insufficient ACS for GRAPPA kernel; enlarge ACS or reduce acceleration.")
        # Deterministic bounded calibration subset; avoid allocating a full mesh.
        dims=(nx-2,yh-yl,zh-zl)
        total=int(np.prod(dims)); stride=max(1,int(np.ceil(total/24000)))
        x,y,z=np.unravel_index(np.arange(0,total,stride),dims)
        x=x+1;y=y+yl;z=z+zl
        A=np.concatenate([data[x+dx,y+dy,z+dz] for dx,dy,dz in offsets],axis=1).astype(np.complex128)
        B=data[x,y,z].astype(np.complex128)
        G=A.conj().T@A; rhs=A.conj().T@B
        lam=p.grappa_lambda*max(float(np.trace(G).real)/len(G),1e-20)
        G.flat[::len(G)+1]+=lam
        W=np.linalg.solve(G,rhs).astype(np.complex64)
        err=float(np.linalg.norm(A@W-B)/max(np.linalg.norm(B),1e-20))
        worst=max(worst,err);minrows=len(x) if minrows is None else min(minrows,len(x))
        # Bound temporary matrix size. Never use reconstructed samples.
        target=np.asarray(targets)
        for start in range(0,len(target),max(1,16384//nx)):
            yz=target[start:start+max(1,16384//nx)]
            x=np.tile(np.arange(nx),len(yz));y=np.repeat(yz[:,0],nx);z=np.repeat(yz[:,1],nx)
            features=[]
            for dx,dy,dz in offsets:
                a,b,c=x+dx,y+dy,z+dz
                valid=(a>=0)&(a<nx)&(b>=0)&(b<ny)&(c>=0)&(c<nz)
                f=np.zeros((len(x),nc),np.complex64)
                idx=np.where(valid)[0]
                idx=idx[acquired[b[idx],c[idx]]]
                f[idx]=data[a[idx],b[idx],c[idx]]
                features.append(f)
            filled[:,x,y,z]=(np.concatenate(features,axis=1)@W).T
    return filled,dict(kernels=len(classes),filled_lines=len(missing),calibration_rows_min=minrows,
        calibration_relative_residual_max=worst,boundary="zero padding outside measured matrix")
