import json
from dataclasses import replace
import numpy as np
from mri_twin.bloch import (gradient_integral,rf_operator,apply_rf,free_evolution,
    line_order,sampling_axes,rf_phase,estimate_work,ScanCancelled)
from mri_twin.geometry import Scanner,WaterSphere
from mri_twin.protocol import Protocol,Hardware,timing,save_protocol,load_protocol
from mri_twin.preview import acquire


def test_free_precession_and_recovery():
    df=np.array([25.,-25.]); t1=np.array([1.,1.]); t2=np.array([.1,.1])
    xy,z=free_evolution(np.ones(2,complex),np.zeros(2),df,t1,t2,.01)
    assert np.allclose(xy,np.exp(-.01/t2-2j*np.pi*df*.01))
    assert np.allclose(z,1-np.exp(-.01/t1))


def test_rf_rotation_and_relaxation():
    p=Protocol(flip_deg=90.,rf_ms=1.)
    h=Hardware(bloch_rf_step_us=10)
    a,b,_=rf_operator(np.array([0.]),np.array([1.]),np.array([1e6]),np.array([1e6]),p,h,timing(p,h))
    xy,z=apply_rf(np.zeros(1,complex),np.ones(1),a,b,0)
    assert np.allclose(xy,[1.+0j],atol=2e-5)
    assert np.allclose(z,0,atol=2e-5)
    xy,z=apply_rf(np.zeros(1,complex),np.ones(1),a,b,np.pi/2)
    assert np.allclose(xy,[1j],atol=2e-5)


def test_finite_slice_profile():
    p=Protocol(matrix=(16,16,1),fov_mm=(180.,180.,2.))
    h=Hardware()
    t=timing(p,h)
    df=np.array([0.,4000.])
    a,b,_=rf_operator(df,np.ones(2),np.full(2,1e6),np.full(2,1e6),p,h,t)
    xy,z=apply_rf(np.zeros(2,complex),np.ones(2),a,b,0)
    assert abs(xy[0])>0.25
    assert abs(xy[1])<.1*abs(xy[0])


def test_actual_signed_line_moments():
    p=Protocol(matrix=(8,8,4))
    h=Hardware()
    t=timing(p,h,ky_index=-3,kz_index=1)
    dc=t["rf_center_s"]+np.asarray(p.te_ms)*1e-3
    k=h.gamma_hz_t*gradient_integral(t["waves"],dc)
    assert np.allclose(k[:,0],0,atol=1e-8)
    assert np.allclose(k[:,1],-3/(p.fov_mm[1]*.001))
    assert np.allclose(k[:,2],1/(p.fov_mm[2]*.001))
    end=h.gamma_hz_t*gradient_integral(t["waves"],p.tr_ms*.001)
    assert np.allclose(end,[p.spoiler_cycles/(p.voxel_mm[0]*.001),0,0],atol=1e-8)


def test_phase_order_and_protocol_roundtrip(tmp_path):
    p=Protocol(matrix=(8,8,4),phase_order="Centric",rf_shape="Hann sinc",rf_tbw=3,
        dummy_scans=7,rf_spoiling_deg=117)
    assert line_order(p)[0]==(4,2)
    assert len(set(line_order(p)))==32
    assert np.isclose(rf_phase(1,p),np.deg2rad(117))
    path=tmp_path/"p.json"; save_protocol(path,p); assert load_protocol(path)==p


def test_direct_adc_single_spin():
    # Exactly one spin at isocentre, no gradient-induced spatial phase.
    s=Scanner(phantom=WaterSphere(radius_m=.001))
    p=Protocol(matrix=(4,4,2),fov_mm=(40.,40.,20.),dummy_scans=0,
        spoiling="Ideal transverse reset")
    h=Hardware(simulation_engine="Bloch",supersampling=1,uniform_b0_offset_hz=25.)
    result=acquire(p,h,s)
    try:
        raw=result["kspace"]
        assert raw.shape==(3,16,4,4,2)
        assert np.isfinite(raw).all()
        a=raw[0,0,2,2,1]; b=raw[1,0,2,2,1]
        assert abs(a)>0
        expected=np.exp(-.004/s.phantom.t2_s-2j*np.pi*25*.004)
        assert np.allclose(b/a,expected,rtol=3e-4,atol=3e-4)
        meta=json.loads(str(result["metadata"]))
        assert meta["engine"]=="Bloch"
        assert meta["bloch"]["spin_count"]==1
    finally:result.close()


def test_bloch_support_and_cancellation():
    p=Protocol(matrix=(8,8,1),fov_mm=(100.,100.,2.),dummy_scans=0)
    s=Scanner()
    h=Hardware(simulation_engine="Bloch",supersampling=1)
    full=replace(h,bloch_support="Full phantom")
    assert len(sampling_axes(p,full,s)[0])>len(sampling_axes(p,h,s)[0])
    assert estimate_work(p,h,s)["tr_count"]==8
    import pytest
    def stop(value):
        if value>=30:raise ScanCancelled("test")
    with pytest.raises(ScanCancelled):
        acquire(p,h,s,stop)
