import numpy as np
from dataclasses import replace
from mri_twin.protocol import Hardware,Protocol,timing
from mri_twin.geometry import Scanner,WaterSphere
from mri_twin.presets import protocol_preset
from mri_twin.prescan import measure,adjust,readiness
from mri_twin.mp2rage import uniform_image
from mri_twin.preview import acquire
from mri_twin.parallel import acquisition_stats

def test_prescan_converges():
    p=Protocol(); q=WaterSphere()
    h=Hardware(uniform_b0_offset_hz=18.,b0_x_ppm=.12,b0_y_ppm=-.09,b0_z_ppm=.08,b0_z2_ppm=.035,b0_xy_ppm=.025,b0_local_ppm=.025,b1_scale=.93)
    before=measure(p,h,q)
    for _ in range(5):h=replace(h,**adjust(p,h,q))
    after=measure(p,h,q)
    assert after["std_hz"]<before["std_hz"]
    assert abs(after["mean_hz"])<abs(before["mean_hz"])
    assert all(readiness(after))

def test_mp2rage_uni():
    a=np.array([1+1j,-1-1j,0],np.complex64)
    b=np.array([1+1j,1+1j,0],np.complex64)
    assert np.allclose(uniform_image(a,b),[.5,-.5,0])

def test_mp2rage_small_acquisition():
    p=replace(protocol_preset("MP2RAGE",3.),matrix=(8,8,4),fov_mm=(200.,200.,200.))
    h=Hardware(simulation_engine="Bloch",bloch_encoding="Steady-state FFT",supersampling=1)
    assert not timing(p,h)["errors"]
    assert acquisition_stats(p)["nominal_scan_time_s"]==(p.matrix[1]+p.dummy_scans)*p.mp_cycle_ms*.001
    out=acquire(p,h,Scanner())
    try:
        assert out["complex_image"].shape==(2,*p.matrix)
        assert np.isfinite(out["mp2rage_uni"]).all()
        assert np.abs(out["mp2rage_uni"]).max()<=.500001
        assert list(out["image_labels"])==["INV1","INV2"]
    finally:out.close()
