"""Experimental, opt-in PCFM pilot for finite-RF Bloch contrast previews.

The model is not MRI-trained. Never alter RF/gradient timing, geometry, PD,
coil sensitivity or k-space sampling using an unvalidated forecast. Only
candidate normalized RF-free transverse evolution is accepted, after checking
the complex prediction against the physical reference at the requested TE.
The speed benefit of preview mode is reduced spatial resolution, not yet AI.
"""
from dataclasses import replace
from pathlib import Path
import importlib.util
import os
import numpy as np

AI_ENGINE="AI-assisted Bloch"

def preview_protocol(p,limit):
    if not limit:return p
    if not 16<=limit<=512:raise ValueError("AI preview matrix limit must be 0 or 16–512.")
    if p.parallel_mode!="Off":return p  # preserve ACS and sampling; no silent change
    n=np.asarray(p.matrix); factor=min(1.,limit/max(n))
    if factor==1:return p
    m=np.maximum([4,4,1 if p.is_2d else 2],np.rint(n*factor)).astype(int)
    return replace(p,matrix=tuple(map(int,m)))

def preview_hardware(h):
    if not 0<=h.ai_preview_supersampling<=4:raise ValueError("Invalid AI preview supersampling.")
    return replace(h,supersampling=min(h.supersampling,h.ai_preview_supersampling)) if h.ai_preview_supersampling else h

def _load_predictor(code,checkpoint,device):
    # Both files are explicitly chosen by the user. Never download or execute
    # remote code automatically. Only safetensors checkpoints are accepted.
    file=Path(code).expanduser().resolve()
    ck=Path(checkpoint).expanduser().resolve()
    if not file.is_file() or file.suffix!=".py":raise FileNotFoundError("Select the upstream PCFM model.py.")
    if not ck.is_file() or ck.suffix.lower()!=".safetensors":raise FileNotFoundError("Select a local PCFM model.safetensors checkpoint.")
    return _load_cached(str(file),str(ck),device,file.stat().st_mtime_ns,ck.stat().st_mtime_ns)

from functools import lru_cache
@lru_cache(maxsize=1)
def _load_cached(code,checkpoint,device,*versions):
    import torch
    spec=importlib.util.spec_from_file_location("_mri_twin_pcfm_upstream",code)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    dev="cuda" if device=="CUDA" or (device=="Auto" and torch.cuda.is_available()) else "cpu"
    return module.PCFMPredictor.from_pretrained(checkpoint,device=dev)

def forecast_factor(predictor,t2_s,df_hz,elapsed_s,tolerance=.002):
    """One exact Bloch free-precession trace followed by a masked forecast.

    The known history consists of 96 physical time points after the final RF
    event. PCFM forecasts the last 32, including the requested echo instant.
    Compare at all forecast times, not only the endpoint. Return complex
    factor only if the entire trajectory passes a strict error bound.
    """
    t2=float(t2_s); df=float(df_hz); elapsed=float(elapsed_s)
    if t2<=0 or elapsed<=0 or not np.isfinite([t2,df,elapsed]).all():return None,float("inf")
    ts=np.linspace(0,elapsed,128)
    true=np.exp((-1/t2-2j*np.pi*df)*ts)
    history=np.stack((true.real[:96],true.imag[:96])).astype(np.float32)
    # Coupled transverse components, no unrelated anatomy or image channels.
    result=predictor.forecast(history,prediction_length=32,graph="CD")
    if hasattr(result,"detach"):result=result.detach().cpu().numpy()
    result=np.asarray(result)
    if result.shape!=(2,32) or not np.isfinite(result).all():return None,float("inf")
    est=result[0]+1j*result[1]
    ref=true[96:]
    error=float(np.max(np.abs(est-ref)/np.maximum(np.abs(ref),.05)))
    if error>tolerance or np.max(np.abs(est))>1.00001:return None,error
    return complex(est[-1]/ref[-1]) if abs(ref[-1])>.05 else None,error

class PCFMAssist:
    def __init__(self,h,predictor=None,max_queries=8):
        self.predictor=predictor; self.max_queries=max_queries; self.cache={}
        self.accepted=0; self.fallback=0; self.max_error=0.; self.failure=""
        self.used_spins=0; self.attempted=0
        if predictor is None:
            code=getattr(h,"pcfm_code_path","") or os.getenv("MRI_TWIN_PCFM_CODE","")
            ck=getattr(h,"pcfm_checkpoint","") or os.getenv("MRI_TWIN_PCFM_CHECKPOINT","")
            if code and ck:
                try:self.predictor=_load_predictor(code,ck,h.fft_backend)
                except Exception as exc:self.failure=f"PCFM could not load: {type(exc).__name__}: {exc}"
            else:self.failure="No local PCFM code and checkpoint configured."
    def apply(self,echo,t2,df,elapsed):
        if self.predictor is None:return echo
        # Exact identical relaxation/frequency groups only. No interpolation
        # across tissue or frequency values. Most heterogeneous maps fall back.
        params=np.column_stack((t2,df)).astype(np.float32)
        values,inv,counts=np.unique(params,axis=0,return_inverse=True,return_counts=True)
        for group in np.argsort(counts)[::-1]:
            if counts[group]<2:break
            x,y=map(float,values[group]); mask=inv==group
            for e,dt in enumerate(elapsed):
                key=(x,y,float(dt))
                if key not in self.cache:
                    if len(self.cache)>=self.max_queries:continue
                    self.attempted+=1
                    try:
                        ratio,error=forecast_factor(self.predictor,x,y,dt)
                        if np.isfinite(error):self.max_error=max(self.max_error,error)
                    except Exception as exc:
                        self.failure=f"PCFM inference failed: {type(exc).__name__}: {exc}"
                        ratio=None; self.predictor=None
                    self.cache[key]=ratio
                    if ratio is None:self.fallback+=1
                    else:self.accepted+=1
                ratio=self.cache[key]
                if ratio is not None:
                    echo[e,mask]*=np.complex64(ratio); self.used_spins+=int(counts[group])
                if self.predictor is None:return echo
        return echo
    def metadata(self):
        return dict(model="SCCH PCFM (experimental RF-free forecast)",attempted=self.attempted,
                    accepted=self.accepted,rejected=self.fallback,used_spin_echoes=self.used_spins,
                    max_relative_error=self.max_error,relative_error_limit=.002,
                    status=("accepted bounded forecast" if self.used_spins else "physics-only fallback"),
                    detail=self.failure or "Unseen or rejected groups use the exact Bloch result.",
                    speedup_claim="None for PCFM; preview spatial resolution may be reduced.")
