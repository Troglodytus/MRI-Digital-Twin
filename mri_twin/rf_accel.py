"""RF acceleration preserving the reference midpoint split and physical inputs."""
from collections import OrderedDict
from threading import RLock
import hashlib
import warnings
import numpy as np

def affine_power(a,b,steps,xp):
    """Composition of identical affine substeps in O(log steps)."""
    out_a=xp.broadcast_to(xp.eye(3,dtype=a.dtype),a.shape).copy()
    out_b=xp.zeros_like(b)
    while steps:
        if steps&1:
            out_b=(a@out_b[...,None])[...,0]+b
            out_a=a@out_a
        steps//=2
        if steps:
            b=(a@b[...,None])[...,0]+b
            a=a@a
    return out_a,out_b

def constant_operator(df,b1,t1,t2,dt,amp,steps,xp=np):
    # Double precision for the small repeated affine powers, then cast to the
    # established float32 RF output. Avoid cumulative cancellation in long T1.
    df,b1,t1,t2=[xp.asarray(x,dtype=xp.float64) for x in (df,b1,t1,t2)]
    uy0=amp*b1;uz0=-2*np.pi*df*dt
    angle=xp.sqrt(uy0**2+uz0**2);safe=xp.where(angle>0,angle,1)
    uy,uz=uy0/safe,uz0/safe
    c=xp.cos(angle);sn=xp.sin(angle);v=1-c
    rot=xp.stack((c,-uz*sn,uy*sn,uz*sn,c+uy*uy*v,uy*uz*v,
                  -uy*sn,uy*uz*v,c+uz*uz*v),axis=1).reshape(-1,3,3)
    e1=xp.exp(-dt/(2*t1));e2=xp.exp(-dt/(2*t2))
    d=xp.stack((e2,e2,e1),axis=1)
    rec=xp.zeros_like(d);rec[:,2]=-xp.expm1(-dt/(2*t1))
    a=d[:,:,None]*rot*d[:,None,:]
    b=d*(rot@rec[...,None])[...,0]+rec
    a,b=affine_power(a,b,steps,xp)
    return a.astype(xp.float32),b.astype(xp.float32)

# One thread per spin, all RF steps in a single launch. Same midpoint split as
# reference; no fast-math flags, no relaxation/frequency quantization.
_CUDA_SOURCE=r"""
extern "C" __global__ void shaped_rf(
 const float* df,const float* b1,const float* t1,const float* t2,
 const float* env,int steps,float dt,float amp,int n,float* A,float* B) {
 int i=blockDim.x*blockIdx.x+threadIdx.x;
 if(i>=n)return;
 float a[9]={1,0,0,0,1,0,0,0,1},b[3]={0,0,0};
 float e1=expf(-dt/(2*t1[i])),e2=expf(-dt/(2*t2[i]));
 float d[3]={e2,e2,e1},rec[3]={0,0,1-e1};
 float uz0=-6.283185307179586f*df[i]*dt;
 for(int k=0;k<steps;k++){
   float uy0=amp*env[k]*b1[i],angle=sqrtf(uy0*uy0+uz0*uz0);
   float safe=angle>0?angle:1,uy=uy0/safe,uz=uz0/safe;
   float sn,c;sincosf(angle,&sn,&c);float v=1-c;
   float r[9]={c,-uz*sn,uy*sn,uz*sn,c+uy*uy*v,uy*uz*v,-uy*sn,uy*uz*v,c+uz*uz*v};
   float nexta[9],nextb[3];
   for(int row=0;row<3;row++){
     for(int col=0;col<3;col++){
       float sum=0;
       for(int j=0;j<3;j++)sum+=r[row*3+j]*d[j]*a[j*3+col];
       nexta[row*3+col]=d[row]*sum;
     }
     float sum=0;
     for(int j=0;j<3;j++)sum+=r[row*3+j]*(d[j]*b[j]+rec[j]);
     nextb[row]=d[row]*sum+rec[row];
   }
   for(int j=0;j<9;j++)a[j]=nexta[j];
   for(int j=0;j<3;j++)b[j]=nextb[j];
 }
 for(int j=0;j<9;j++)A[i*9+j]=a[j];
 for(int j=0;j<3;j++)B[i*3+j]=b[j];
}
"""
_kernel=None
_cuda_disabled=False
def shaped_cuda_operator(df,b1,t1,t2,dt,amp,env,xp):
    global _kernel,_cuda_disabled
    if _cuda_disabled:return None
    try:
        if _kernel is None:_kernel=xp.RawKernel(_CUDA_SOURCE,"shaped_rf")
        arrays=[xp.ascontiguousarray(x,dtype=xp.float32) for x in (df,b1,t1,t2)]
        n=len(arrays[0]);a=xp.empty((n,3,3),xp.float32);b=xp.empty((n,3),xp.float32)
        if n:
            _kernel(((n+127)//128,),(128,),(*arrays,xp.asarray(env,dtype=xp.float32),
                np.int32(len(env)),np.float32(dt),np.float32(amp),np.int32(n),a,b))
        return a,b
    except Exception as exc:
        _cuda_disabled=True
        warnings.warn(f"Fused RF CUDA kernel unavailable; using reference CuPy integration: {exc}",RuntimeWarning)
        return None

# Exact reuse only. Cache immutable host results, independent of GPU contexts.
# Bounded to 64 MiB; no unbounded growth across volumes or protocols.
_CACHE=OrderedDict()
_LOCK=RLock()
_BYTES=0
_LIMIT=64*1024**2
_HITS=0
_MISSES=0
def clear_rf_cache():
    global _BYTES,_HITS,_MISSES
    with _LOCK:
        _CACHE.clear();_BYTES=0;_HITS=0;_MISSES=0

def rf_cache_info():
    with _LOCK:return dict(entries=len(_CACHE),bytes=_BYTES,hits=_HITS,misses=_MISSES)

def grouped_rf_operator(params,p,h,t,xp=np):
    """Exact local-parameter grouping and bounded reuse across batches/scans."""
    from .bloch import rf_operator
    global _BYTES,_HITS,_MISSES
    unique,ids=np.unique(np.asarray(params,dtype=np.float32),axis=0,return_inverse=True)
    env=np.ascontiguousarray(t["rf"]["envelope"],dtype=np.float64)
    digest=hashlib.blake2b(unique.tobytes(),digest_size=32).digest()
    key=(len(unique),digest,p.rf_ms,p.rf_shape,p.rf_tbw,p.is_2d,h.gamma_hz_t,
         h.bloch_rf_step_us,float(t["rf"]["b1_ut"]),env.tobytes(), "CPU" if xp is np else "CUDA")
    with _LOCK:
        value=_CACHE.get(key)
        if value is not None:_HITS+=1;_CACHE.move_to_end(key)
        else:_MISSES+=1
    if value is None:
        a,b,steps=rf_operator(*unique.T,p,h,t,xp)
        # Keep small tables; large continuous-map chunks should not evict all.
        size=a.nbytes+b.nbytes
        if size<=4*1024**2:
            aa=np.array(a,copy=True) if xp is np else xp.asnumpy(a)
            bb=np.array(b,copy=True) if xp is np else xp.asnumpy(b)
            aa.setflags(write=False);bb.setflags(write=False)
            with _LOCK:
                if key not in _CACHE:
                    while _CACHE and _BYTES+size>_LIMIT:
                        _,old=_CACHE.popitem(last=False);_BYTES-=old[0].nbytes+old[1].nbytes
                    _CACHE[key]=(aa,bb,steps);_BYTES+=size
    else:
        a,b,steps=value
        a=xp.asarray(a);b=xp.asarray(b)
    idx=xp.asarray(ids)
    return a[idx],b[idx],steps
