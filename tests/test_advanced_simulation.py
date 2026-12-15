import json
import numpy as np
import pytest
from mri_twin.geometry import Scanner, WaterSphere
from mri_twin.protocol import Hardware, Protocol, timing, rf_estimate, save_protocol, load_protocol
from mri_twin.preview import acquire, tissue_parameters, occupancy, grid_axes
from mri_twin.field_model import shim_fit, maps_at


def test_requested_single_slice_timing(tmp_path):
    p=Protocol(matrix=(128,128,1),fov_mm=(180.,180.,2.))
    h=Hardware()
    t=timing(p,h)
    assert p.is_2d
    assert not t["errors"]
    assert np.allclose(p.voxel_mm,(1.40625,1.40625,2.))
    assert np.isclose(p.scan_time_s,3.072)
    assert np.isclose(t["slice_gradient_mt_m"],4/(h.gamma_hz_t*.001*.002)*1000)
    assert len(t["waves"]["Gz"])==2
    for i,(start,end) in enumerate(t["adc"]):
        dc=64 if i%2==0 else 63
        assert np.isclose(start+(dc+.5)*t["dwell_s"],t["rf_center_s"]+p.te_ms[i]*.001)
    path=tmp_path/"slice.json"
    save_protocol(path,p)
    assert load_protocol(path)==p
    assert timing(p,Hardware(nucleus="2H"))["errors"]


def test_deuterium_frequency_and_tissues():
    h=Hardware(nucleus="2H",b0_t=3.)
    assert np.isclose(h.larmor_hz,19.608e6)
    p=Protocol()
    assert np.isclose(rf_estimate(p,h)["b1_ut"]/rf_estimate(p,Hardware())["b1_ut"],42.57747892/6.536)
    ts=tissue_parameters(Scanner(phantom=WaterSphere(inner_radius_m=.035)),h)
    assert ts[0]["pd"]>0 and ts[1]["pd"]==0
    assert ts[0]["offset_hz"]==ts[1]["offset_hz"]


def test_brain_analytic_labels():
    q=WaterSphere(kind="brain")
    a=np.linspace(-.08,.08,65)
    labels=q.tissue_labels(np.stack(np.meshgrid(a,a,a,indexing="ij"),axis=-1))
    assert set(np.unique(labels))=={0,1,2,3,4}


def test_shim_reduces_linear_and_quadratic_errors():
    p=Protocol(matrix=(24,24,1),fov_mm=(180.,180.,2.))
    q=WaterSphere(inner_radius_m=.035)
    h=Hardware(b0_x_ppm=1,b0_y_ppm=-.5,b0_z2_ppm=.7,b0_xy_ppm=.4,shim_mode="Second order")
    fit,stats=shim_fit(p,h,q)
    assert len(fit)==9
    assert stats["post_rms_hz"] < .01*stats["pre_rms_hz"]
    h.b0_local_ppm=.8
    fit,stats=shim_fit(p,h,q)
    assert stats["post_rms_hz"]>0
    assert stats["post_rms_hz"]<stats["pre_rms_hz"]


def test_partial_volume_and_slice_scan():
    p=Protocol(matrix=(32,32,1),fov_mm=(180.,180.,2.))
    s=Scanner(phantom=WaterSphere(inner_radius_m=.035))
    h=Hardware(supersampling=4)
    _,fractions=occupancy(grid_axes(p),p,s,slice(0,1),tissue_parameters(s,h),h)
    assert np.all(fractions.sum(axis=0)<=1)
    assert np.any((fractions>0)&(fractions<1))
    result=acquire(p,h,s)
    try:
        assert result["kspace"].shape==(3,16,32,32,1)
        assert np.isclose(result["affine_mm"][2,2],2.)
        assert np.allclose(result["tissue_fractions"],fractions)
        assert np.isfinite(result["complex_image"]).all()
        assert not np.allclose(result["complex_image"][0],result["complex_image"][2])
    finally:result.close()


def test_artifact_controls_and_field_export(tmp_path):
    from mri_twin.exports import export_selected
    p=Protocol(matrix=(16,16,1),fov_mm=(180.,180.,2.))
    s=Scanner(phantom=WaterSphere(inner_radius_m=.035))
    h=Hardware(ghost_deg=30.,kspace_fraction_pct=50.,b0_x_ppm=.4,b1_x_pct=20.,field_bins=4,noise_std=.001)
    out=acquire(p,h,s)
    try:
        assert np.count_nonzero(out["acquired_mask"])==8*8
        assert np.all(out["kspace"][:,:,~out["acquired_mask"].astype(bool)]==0)
        assert np.ptp(out["b0_post_hz"])>0
        assert np.ptp(out["b1_scale_map"])>0
        assert json.loads(str(out["metadata"]))["fft_backend"].startswith("CPU")
        export_selected(tmp_path,out,["b0_pre_hz","b0_post_hz","b1_scale_map","tissue_fractions","acquired_mask"])
        assert np.array_equal(np.load(tmp_path/"b0_post_hz.npy"),out["b0_post_hz"])
    finally:out.close()


def test_ghost_phase_exact():
    p=Protocol(matrix=(16,16,1),fov_mm=(180.,180.,2.))
    s=Scanner()
    a=acquire(p,Hardware(),s)
    b=None
    try:
        b=acquire(p,Hardware(ghost_deg=40),s)
        expected=np.exp(1j*np.deg2rad(40)/2*((-1.)**np.arange(16)))
        assert np.allclose(b["kspace"],a["kspace"]*expected[None,None,None,:,None],atol=1e-5)
    finally:
        if b is not None:b.close()
        a.close()
