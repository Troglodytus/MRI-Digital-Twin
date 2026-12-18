"""Small opt-in PCFM what-if benchmark for a finite-RF GRE parameter sweep.

Usage: python -m mri_twin.pcfm_benchmark --code /path/model.py --checkpoint /path/model.safetensors
Ordered protocol samples are not a physical time series. This is a feasibility
test of transfer, not MRI training or a shortcut used by the full acquisition.
"""
import argparse,json,time
from dataclasses import replace
import numpy as np
from .protocol import Protocol,Hardware,timing
from .fast_bloch import steady_state_spins
from .pcfm_assist import _load_predictor

TISSUES={"WM":(.85,.040),"GM":(1.35,.055),"CSF":(4.,.5)}

def sweep_reference():
    """Generate exact finite-RF Bloch responses for representative 3T tissues."""
    p=Protocol(matrix=(16,16,16),readout="Monopolar",dummy_scans=0)
    h=Hardware(simulation_engine="Bloch",bloch_encoding="Steady-state FFT",supersampling=1)
    t=np.arange(128,dtype=float);phase=2*np.pi*t/48
    controls=np.array([40+10*np.sin(phase),10+4*np.sin(phase+.4),20+10*np.cos(phase)])
    # Known new intervention: jointly step TR/FA and vary TE within the training context range.
    controls[:,96:]=[np.linspace(34,48,32),np.linspace(6,14,32),np.linspace(28,12,32)]
    vals=[];tstart=time.perf_counter()
    for tr,te,fa in controls.T:
        q=replace(p,tr_ms=float(tr),te_ms=(float(te),),flip_deg=float(fa))
        tt=timing(q,h,0,0)
        if tt["errors"]:raise ValueError("; ".join(tt["errors"]))
        echo,_=steady_state_spins(q,h,tt,np.zeros((3,3)),np.array([v[0] for v in TISSUES.values()]),
                                  np.array([v[1] for v in TISSUES.values()]),np.zeros(3),np.ones(3))
        vals.append(echo[0])
    return controls,np.stack(vals,axis=1),time.perf_counter()-tstart

def evaluate(predictor,controls,reference):
    report={}
    for i,name in enumerate(TISSUES):
        truth=reference[i];masked=np.stack((truth.real,truth.imag)).copy()
        masked[:,96:]=0. # future targets are genuinely hidden
        window=np.vstack((controls,masked)).astype(np.float32)
        graph=[(driver,target,0.) for driver in range(3) for target in (3,4)]+[(3,4,0.),(4,3,0.)]
        t=time.perf_counter()
        pred=predictor.what_if(window,context_length=96,masked_nodes=[3,4],graph=graph,glue=False)
        if hasattr(pred,"detach"):pred=pred.detach().cpu().numpy()
        pred=np.asarray(pred)
        if pred.shape!=window.shape or not np.isfinite(pred).all():
            report[name]=dict(error="Invalid model response");continue
        z=pred[3,96:]+1j*pred[4,96:];target=truth[96:]
        err=np.abs(z-target)/np.maximum(np.abs(target),.05)
        report[name]=dict(inference_s=time.perf_counter()-t,mean_complex_relative_error=float(err.mean()),
            max_complex_relative_error=float(err.max()),passes_pilot_gate=bool(err.max()<=.002))
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code",required=True);parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--device",choices=("Auto","CPU","CUDA"),default="Auto")
    args=parser.parse_args()
    c,r,seconds=sweep_reference()
    model=_load_predictor(args.code,args.checkpoint,args.device)
    print(json.dumps(dict(reference_bloch_runtime_s=seconds,context=96,horizon=32,
        result=evaluate(model,c,r),note="Ordered GRE parameter sweep, not physical telemetry; no MRI validation or acceleration claim."),indent=2))
if __name__=="__main__":main()
