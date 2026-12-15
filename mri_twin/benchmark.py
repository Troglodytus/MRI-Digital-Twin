"""Local benchmark: compare direct and accelerated Bloch under matched assumptions."""
import argparse,json,time
from dataclasses import replace
import numpy as np
from mri_twin.protocol import Protocol,Hardware
from mri_twin.geometry import Scanner,WaterSphere
from mri_twin.preview import acquire


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--matrix",type=int,default=32)
    parser.add_argument("--device",choices=("CPU","Auto","CUDA"),default="Auto")
    parser.add_argument("--supersampling",type=int,default=1)
    args=parser.parse_args()
    # Long TR + ideal transverse reset isolates encoding from transient effects.
    p=Protocol(matrix=(args.matrix,args.matrix,1),fov_mm=(180.,180.,2.),
        tr_ms=20000.,dummy_scans=2,spoiling="Ideal transverse reset")
    h=Hardware(simulation_engine="Bloch",fft_backend=args.device,supersampling=args.supersampling,
        bloch_readout_nodes=65)
    s=Scanner(phantom=WaterSphere(inner_radius_m=.035))
    results=[]; seconds=[]
    try:
        for mode in ("Direct","Steady-state FFT"):
            t=time.perf_counter()
            results.append(acquire(p,replace(h,bloch_encoding=mode),s))
            seconds.append(time.perf_counter()-t)
        a,b=results
        def error(x,y):return float(np.linalg.norm(x-y)/max(np.linalg.norm(x),1e-12))
        print(json.dumps(dict(direct_seconds=seconds[0],fft_seconds=seconds[1],
            speedup=seconds[0]/seconds[1],complex_kspace_relative_l2=error(a["kspace"],b["kspace"]),
            complex_image_relative_l2=error(a["complex_image"],b["complex_image"]),
            direct_backend=json.loads(str(a["metadata"]))["fft_backend"],
            fft_backend=json.loads(str(b["metadata"]))["fft_backend"],
            readout_interpolation_bound=json.loads(str(b["metadata"]))["bloch"]["readout_interpolation_bound"]),indent=2))
    finally:
        for r in results:r.close()


if __name__=="__main__":main()
