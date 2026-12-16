"""Selective scientific data export. NPY retains exact dtype and axis order."""
import json
from pathlib import Path
import numpy as np
from scipy.fft import fftn, ifftn, fftshift, ifftshift

PRODUCTS={
    "clearswi":"CLEAR-SWI image (NPY)",
    "qsm_ppm":"QSM susceptibility (ppm, NPY)",
    "mp2rage_uni":"MP2RAGE signed UNI (NPY)",
    "nifti_mp2rage_uni":"MP2RAGE signed UNI (NIfTI)",
    "kspace":"Acquired complex k-space (missing samples zero)",
    "reconstructed_kspace":"GRAPPA-filled k-space (all echoes and coils)",
    "acs_mask":"Acquired ACS calibration mask",
    "coil_images":"Individual complex coil images (all echoes; reconstruction filter applied)",
    "complex_image":"Coil-combined complex images (all echoes)",
    "magnitude":"Magnitude (all echoes, NPY)",
    "phase_rad":"Wrapped phase, radians (all echoes, NPY)",
    "receive_sensitivity":"Complex receive sensitivity maps",
    "receive_magnitude":"Receive sensitivity magnitude maps",
    "receive_phase":"Receive sensitivity phase maps (rad)",
    "tissue_labels":"Tissue labels (0 air / 1 water / 2 fat / 3 GM / 4 WM)",
    "tissue_fractions":"Subvoxel tissue volume fractions (tissue,x,y,z)",
    "relative_pd_map":"Relative proton density map (when available)",
    "t1_map_s":"T1 map (seconds)",
    "t2_map_s":"T2 map (seconds; measured or assumed)",
    "t2star_map_s":"T2* map (seconds)",
    "b0_pre_hz":"B0 before shim (Hz)",
    "b0_post_hz":"B0 after shim (Hz)",
    "b1_scale_map":"Relative B1+ map",
    "acquired_mask":"Cartesian acquired k-space mask",
    "individual_echoes":"Separate magnitude + phase NIfTI for every echo",
    "nifti_magnitude":"Multi-echo magnitude NIfTI (x,y,z,echo)",
    "nifti_phase":"Multi-echo phase NIfTI (x,y,z,echo; rad)",
    "echo_mean_magnitude":"Across-echo arithmetic mean magnitude",
    "echo_rss_magnitude":"Across-echo RSS magnitude",
    "echo_coherent_mean":"Across-echo coherent complex mean + magnitude + phase",
}


def export_selected(folder,result,keys):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    keys=set(keys)
    if not keys or not keys<=PRODUCTS.keys():raise ValueError("Select valid export products.")
    # No silent overwriting: export into a newly created empty subdirectory.
    if any(folder.iterdir()):raise ValueError("Select an empty export directory.")
    affine=result["affine_mm"]
    meta=json.loads(str(result["metadata"]))
    def nifti(name,data):
        import nibabel as nib
        image=nib.Nifti1Image(data,affine)
        image.header.set_xyzt_units("mm")
        nib.save(image,folder/(name+".nii"))
    def write_chunks(name,shape,dtype,iterator):
        a=np.lib.format.open_memmap(folder/(name+".npy"),mode="w+",dtype=dtype,shape=shape)
        try:
            for index,values in iterator:a[index]=values
            a.flush()
        finally:
            a._mmap.close()
    for k in keys:
        if k in result:
            np.save(folder/(k+".npy"),result[k],allow_pickle=False)
        elif k=="nifti_mp2rage_uni":nifti(k,result["mp2rage_uni"])
        elif k=="coil_images":
            raw=result.get("reconstructed_kspace",result["kspace"])
            shape=raw.shape[2:]
            window=1.
            if meta.get("hardware",{}).get("apodization")=="Hann":
                w=[np.hanning(n).astype(np.float32) if n>2 else np.ones(n,np.float32) for n in shape]
                window=w[0][:,None,None]*w[1][None,:,None]*w[2][None,None,:]
            write_chunks(k,raw.shape,np.complex64,(((e,c),fftshift(ifftn(ifftshift(raw[e,c]*window)))) for e in range(raw.shape[0]) for c in range(raw.shape[1])))
        elif k in ("receive_magnitude","receive_phase"):
            a=result["receive_sensitivity"]; fn=np.abs if k=="receive_magnitude" else np.angle
            write_chunks(k,a.shape,np.float32,((c,fn(a[c])) for c in range(a.shape[0])))
        elif k=="individual_echoes":
            for e,te in enumerate(result["te_ms"]):
                for name in ("magnitude","phase_rad"):
                    nifti(f"echo_{e+1:02d}_TE_{te:g}ms_{name}",result[name][e])
        elif k in ("nifti_magnitude","nifti_phase"):
            name="magnitude" if k=="nifti_magnitude" else "phase_rad"
            nifti(k,np.moveaxis(result[name],0,-1))
        elif k in ("echo_mean_magnitude","echo_rss_magnitude","echo_coherent_mean"):
            a=result["complex_image"] if k=="echo_coherent_mean" else result["magnitude"]
            acc=np.zeros(a.shape[1:],np.complex64 if k=="echo_coherent_mean" else np.float32)
            for e in range(a.shape[0]):
                acc+=a[e]**2 if k=="echo_rss_magnitude" else a[e]
            if k=="echo_rss_magnitude":np.sqrt(acc,out=acc)
            else:acc/=a.shape[0]
            np.save(folder/(k+".npy"),acc,allow_pickle=False)
            if k=="echo_coherent_mean":
                np.save(folder/"echo_coherent_mean_magnitude.npy",np.abs(acc),allow_pickle=False)
                np.save(folder/"echo_coherent_mean_phase_rad.npy",np.angle(acc),allow_pickle=False)
    for k in ("epi_adc_times_s","epi_line_polarity","image_labels"):
        if k in result:np.save(folder/(k+".npy"),result[k],allow_pickle=False)
    for k in ("affine_mm","te_ms","adc_time_from_rf_center_s","readout_polarity","receive_scale_t_per_a"):
        np.save(folder/(k+".npy"),result[k],allow_pickle=False)
    meta=json.loads(str(result["metadata"]))
    meta["export_products"]=sorted(keys)
    meta["echo_combinations"]="Arithmetic mean/RSS magnitude and coherent complex mean are distinct; coherent phase can cancel and is not a field map. NIfTI stacks x,y,z,echo; use te_ms.npy for nonuniform TE."
    (folder/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
