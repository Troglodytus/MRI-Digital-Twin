import numpy as np
import pytest
from mri_twin.protocol import Hardware, Protocol, timing, rf_estimate, save_protocol, load_protocol, GAMMA_HZ_T
from mri_twin.geometry import Scanner
from mri_twin.preview import loop_field, acquire


def test_default_protocol_and_roundtrip(tmp_path):
    p=Protocol(); h=Hardware()
    t=timing(p,h)
    assert not t["errors"]
    assert t["min_tr_ms"] < p.tr_ms
    path=tmp_path/"test.json"; save_protocol(path,p)
    assert load_protocol(path)==p
    assert np.isclose(p.scan_time_s,98.304)


@pytest.mark.parametrize("n",[63,64])
@pytest.mark.parametrize("polarity",["Monopolar","Bipolar"])
def test_adc_dc_and_gradient_moments(n,polarity):
    p=Protocol(matrix=(n,64,64),readout=polarity)
    t=timing(p,Hardware())
    assert not t["errors"]
    def integral_at(time):
        area=0.
        for start,rise,fall,end,peak in t["waves"]["Gx"]:
            if time<=start: continue
            if time<rise: area+=peak*(time-start)**2/(2*(rise-start))
            elif time<=fall: area+=peak*((rise-start)/2+time-rise)
            elif time<end:
                x=time-fall
                area+=peak*((rise-start)/2+fall-rise+x-x*x/(2*(end-fall)))
            else: area+=peak*((rise-start)/2+fall-rise+(end-fall)/2)
        return area
    for i,(start,end) in enumerate(t["adc"]):
        times=start+(np.arange(n)+.5)*t["dwell_s"]
        sign=-1 if polarity=="Bipolar" and i%2 else 1
        expected=np.arange(n)-n//2
        if sign<0: expected=expected[::-1]
        k=np.array([integral_at(x)*GAMMA_HZ_T for x in times])
        assert np.allclose(k,expected/(p.fov_mm[0]*1e-3),atol=1e-7)
        assert np.isclose(times[np.where(expected==0)[0][0]],(p.te_ms[i]+p.rf_ms/2)*1e-3)


def test_invalid_timing_and_sar():
    assert timing(Protocol(tr_ms=18),Hardware())["errors"]
    p=Protocol(); h=Hardware(absorption_w_per_ut2=2,absorbing_mass_kg=2)
    r=rf_estimate(p,h)
    assert np.isclose(r["sar_w_kg"],r["b1_rms_ut"]**2)
    assert rf_estimate(p,Hardware())["sar_w_kg"] is None


def test_loop_field_analytic_axis():
    loop=Scanner().receive.loops()[0]
    z=np.array([0.,.04,.10])
    n=np.asarray(loop.normal); a=loop.radius_m
    b=loop_field(np.asarray(loop.center_m)+z[:,None]*n,loop)
    expected=4*np.pi*1e-7*a*a/(2*(a*a+z*z)**1.5)
    assert np.allclose(b,expected[:,None]*n,rtol=1e-10,atol=1e-15)


def test_small_preview():
    p=Protocol(matrix=(16,16,16)); h=Hardware()
    out=acquire(p,h)
    assert out["kspace"].shape==(3,16,16,16,16)
    assert out["magnitude"].shape==(3,16,16,16)
    assert np.isfinite(out["complex_image"]).all()
    assert np.allclose(out["adc_time_from_rf_center_s"][:,8],np.array(p.te_ms)/1000)
    assert np.allclose(out["phase_rad"][:,8,8,8],0,atol=1e-4)
    assert np.all(np.diff(out["magnitude"][:,8,8,8])<0)
