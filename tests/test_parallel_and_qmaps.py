from dataclasses import replace
import numpy as np
import pytest
from mri_twin.protocol import Protocol,Hardware,save_protocol,load_protocol
from mri_twin.parallel import sampling,acquisition_stats,grappa,ordered_lines,validate_parallel
from mri_twin.preview import acquire
from mri_twin.geometry import Scanner,WaterSphere


def test_grappa_sampling_and_time():
    p=Protocol(matrix=(16,64,1),parallel_mode="GRAPPA",accel_y=2,acs_y=16)
    m,l,a=sampling(p)
    assert l.sum()==32 and a.sum()==16 and m.sum()==40
    assert len(ordered_lines(p))==40
    st=acquisition_stats(p)
    assert st["effective_acceleration"]==64/40
    assert st["nominal_scan_time_s"]==pytest.approx((40+p.dummy_scans)*p.tr_ms*.001)


def test_caipi_stagger():
    p=Protocol(matrix=(16,32,16),parallel_mode="CAIPIRINHA",accel_y=2,accel_z=2,caipi_shift=1,acs_y=8,acs_z=5)
    validate_parallel(p)
    m,l,a=sampling(p)
    assert np.all(l[::2,8]) and np.all(l[1::2,10])
    assert not l[:,9].any()
    assert m.sum()>=l.sum() and (m[a]).all()
    assert np.array_equal(m,l|a)


@pytest.mark.parametrize("mode",["GRAPPA","CAIPIRINHA"])
def test_calibrated_reconstruction_preserves_measured(mode):
    p=Protocol(matrix=(24,32,16),parallel_mode=mode,accel_y=2,accel_z=2,acs_y=16,acs_z=12)
    m,_,_=sampling(p)
    # Smooth complex k-space with correlated coils, a deterministic numerical
    # sanity test (not proof of clinical GRAPPA fidelity).
    x,y,z=np.meshgrid(np.linspace(-1,1,24),np.linspace(-1,1,32),np.linspace(-1,1,16),indexing="ij")
    signal=np.exp(-3*(x*x+y*y+z*z))*np.exp(1j*(x+.3*y))
    full=np.stack([signal,signal*(1+.1*y),signal*(1+.2*z),signal*np.exp(.1j*y)]).astype(np.complex64)
    raw=full*m[None,None,:,:]
    filled,info=grappa(raw,p)
    assert np.array_equal(filled[:,:,m],raw[:,:,m])
    assert np.isfinite(filled).all() and info["filled_lines"]==int((~m).sum())
    assert np.linalg.norm(filled-full)<np.linalg.norm(raw-full)


def test_parallel_acquisition_and_export(tmp_path):
    p=Protocol(matrix=(12,24,1),fov_mm=(180.,180.,4.),parallel_mode="GRAPPA",accel_y=2,acs_y=8)
    h=Hardware(simulation_engine="Analytical",supersampling=1)
    result=acquire(p,h,Scanner(phantom=WaterSphere(inner_radius_m=.035)))
    try:
        m=result["acquired_mask"].astype(bool)
        assert not m.all()
        assert np.all(result["kspace"][:,:,~m]==0)
        assert np.array_equal(result["kspace"][:,:,m],result["reconstructed_kspace"][:,:,m])
        from mri_twin.exports import export_selected
        export_selected(tmp_path/"export",result,["kspace","reconstructed_kspace","acs_mask"])
        assert (tmp_path/"export"/"reconstructed_kspace.npy").is_file()
    finally:result.close()
    f=tmp_path/"seq.json";save_protocol(f,p);assert load_protocol(f)==p


def test_quantitative_relaxation_units(tmp_path):
    nib=pytest.importorskip("nibabel");pytest.importorskip("pyvista")
    from mri_twin.pd_volume import PDVolume
    from mri_twin.importers import load_nifti
    affine=np.diag([2.,2.,2.,1.]); shape=(5,5,5)
    for name,value in (("pd",1.),("r1",.8),("t2",100.),("r2star",25.)):
        nib.save(nib.Nifti1Image(np.full(shape,value,np.float32),affine),tmp_path/(name+".nii"))
    model=load_nifti(tmp_path/"pd.nii")
    q=PDVolume.from_model(model,1.2,.08,.05).with_relaxation_maps(model,[
        dict(parameter="T1",unit="s^-1",path=tmp_path/"r1.nii"),
        dict(parameter="T2",unit="ms",path=tmp_path/"t2.nii"),
        dict(parameter="T2star",unit="s^-1",path=tmp_path/"r2star.nii")],3.)
    assert q.quantitative and q.valid_pd_fraction==1.
    assert np.allclose(np.array(q.relaxation_at(np.array([[0.,0.,0.]]))).ravel(),[1.25,.1,.04])
    assert q.map_reference_b0_t==3.
