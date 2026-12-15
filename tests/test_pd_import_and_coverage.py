import json
import numpy as np
import nibabel as nib
import pytest
from mri_twin.geometry import Scanner
from mri_twin.protocol import Protocol, Hardware
from mri_twin.preview import acquire, validate_preview
from mri_twin.importers import load_nifti,nifti_frames
from mri_twin.pd_volume import PDVolume


def test_partial_fov_warns_but_acquires():
    p=Protocol(matrix=(16,16,1),fov_mm=(100.,100.,2.))
    h=Hardware(); s=Scanner()
    assert "cropped" in validate_preview(p,h,s)["coverage_warning"]
    out=acquire(p,h,s)
    try:
        assert out["kspace"].shape==(3,16,16,16,1)
        assert np.isfinite(out["complex_image"]).all()
        assert "cropped" in json.loads(str(out["metadata"]))["coverage_warning"]
    finally:out.close()


def test_singleton_and_frame_selection(tmp_path):
    p=tmp_path/"frames.nii.gz"
    data=np.ones((5,6,7,2),np.float32); data[...,1]*=3
    nib.save(nib.Nifti1Image(data,np.eye(4)),p)
    assert nifti_frames(p)==2
    assert np.allclose(load_nifti(p,1).dataset.point_data["intensity"],3)
    p=tmp_path/"singleton.nii"
    nib.save(nib.Nifti1Image(data[...,:1],np.eye(4)),p)
    assert nifti_frames(p)==1
    assert load_nifti(p).dataset.dimensions==(5,6,7)


def test_sheared_affine(tmp_path):
    p=tmp_path/"shear.nii"
    affine=np.eye(4); affine[0,1]=.2
    nib.save(nib.Nifti1Image(np.ones((8,8,8),np.float32),affine),p)
    model=load_nifti(p)
    assert np.allclose(model.original_affine_mm,affine)
    assert "resampled" in model.description
    assert np.allclose(model.dataset.center,0)


def test_pd_proxy_preserves_intensity_ratio(tmp_path):
    path=tmp_path/"pd.nii"
    data=np.ones((17,17,17),np.float32); data[:8]*=.5
    affine=np.diag([8.,8.,8.,1.])
    nib.save(nib.Nifti1Image(data,affine),path)
    proxy=PDVolume.from_model(load_nifti(path),1.2,.08,.05)
    assert np.allclose(proxy.pd_at(np.array([[-.032,0,0],[.032,0,0]])),[.5,1.])
    p=Protocol(matrix=(16,16,1),fov_mm=(128.,128.,2.))
    out=acquire(p,Hardware(),Scanner(phantom=proxy))
    try:
        assert "relative_pd_map" in out
        assert np.isclose(out["relative_pd_map"][4,8,0],.5)
        assert np.isclose(out["relative_pd_map"][12,8,0],1.)
        assert np.isfinite(out["complex_image"]).all()
        assert json.loads(str(out["metadata"]))["phantom"]["kind"]=="pd_volume"
    finally:out.close()



def test_tiny_quaternion_retry_and_restore(tmp_path,monkeypatch):
    path=tmp_path/"roundoff.nii"
    nib.save(nib.Nifti1Image(np.ones((5,5,5),np.float32),np.eye(4)),path)
    real=nib.load
    original=nib.Nifti1Header.quaternion_threshold
    calls=[]
    def load_with_roundoff(*args,**kwargs):
        calls.append(nib.Nifti1Header.quaternion_threshold)
        if len(calls)==1:raise ValueError("w2 should be positive, but is -4.5e-17")
        return real(*args,**kwargs)
    monkeypatch.setattr(nib,"load",load_with_roundoff)
    model=load_nifti(path)
    assert "roundoff tolerated" in model.description
    assert len(calls)==2
    assert nib.Nifti1Header.quaternion_threshold==original
