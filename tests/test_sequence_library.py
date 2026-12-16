import json
from dataclasses import replace
import numpy as np
import pytest
from mri_twin.protocol import Protocol,Hardware,timing,save_protocol,load_protocol
from mri_twin.presets import PRESET_NAMES,protocol_preset,adapt_protocol,relaxation_defaults
from mri_twin.geometry import Scanner,WaterSphere
from mri_twin.bloch import gradient_integral,estimate_work
from mri_twin.preview import acquire
from mri_twin.session import write_session,read_session


@pytest.mark.parametrize("b0",[1.5,3.,7.])
@pytest.mark.parametrize("name",PRESET_NAMES)
def test_example_protocol_timing(name,b0):
    h=Hardware(b0_t=b0)
    p=protocol_preset(name,b0)
    t=timing(p,h)
    assert not t["errors"],(name,b0,t["errors"])
    assert t["min_tr_ms"]<=p.tr_ms
    assert t["rf"]["b1_ut"]<=h.rf_max_ut


def test_field_adaptation_preserves_geometry_and_hardware():
    p=Protocol(matrix=(128,128,1),fov_mm=(180.,180.,2.),center_mm=(1.,2.,3.))
    h=Hardware(b0_t=7.)
    q=adapt_protocol(p,h,"SWI")
    assert q.matrix==p.matrix and q.fov_mm==p.fov_mm and q.center_mm==p.center_mm
    assert q.te_ms==(4.,8.,12.,16.)
    assert h.gradient_max_mt_m==80.
    assert relaxation_defaults(7.)[0]>relaxation_defaults(3.)[0]


def test_spin_echo_refocusing_and_direct_adc():
    # One spatial spin: refocusing must reverse static off-resonance phase.
    s=Scanner(phantom=WaterSphere(radius_m=.001))
    p=Protocol(family="Spin Echo",name="SE",matrix=(4,4,2),fov_mm=(40.,40.,20.),
        te_ms=(60.,),tr_ms=10000.,flip_deg=90.,rf_ms=.5,refocus_ms=1.,
        dummy_scans=0,spoiling="Ideal transverse reset",readout="Monopolar")
    h=Hardware(simulation_engine="Bloch",supersampling=1,bloch_decay="Intrinsic T2")
    t=timing(p,h)
    assert not t["errors"]
    pulses=t["rf_events"]
    assert len(pulses)==2
    assert np.isclose(pulses[1]["start"]+pulses[1]["duration"]/2-t["rf_center_s"],.030)
    a=acquire(p,h,s);b=None
    try:
        b=acquire(p,replace(h,uniform_b0_offset_hz=13.),s)
        v=a["kspace"][0,0,2,2,1];w=b["kspace"][0,0,2,2,1]
        assert abs(v)>0
        assert np.isclose(abs(w/v),1,atol=.02)
        assert abs(np.angle(w/v))<.1
        assert json.loads(str(b["metadata"]))["bloch"]["family"]=="Spin Echo"
    finally:
        if b is not None:b.close()
        a.close()


def test_epi_cartesian_moments_and_image():
    p=replace(protocol_preset("EPI",3.),matrix=(16,16,1),te_ms=(25.,),dummy_scans=0)
    h=Hardware(simulation_engine="Bloch",supersampling=1)
    t=timing(p,h)
    assert not t["errors"],t["errors"]
    assert len(t["adc"])==16 and p.shots_per_average==1
    assert estimate_work(p,h,Scanner())["tr_count"]==1
    for (a,b),(y,z,sign) in zip(t["adc"],t["adc_labels"]):
        times=a+(np.arange(16)+.5)*t["dwell_s"]
        k=h.gamma_hz_t*gradient_integral(t["waves"],times)
        x=np.arange(16)-8
        if sign<0:x=x[::-1]
        assert np.allclose(k[:,0],x/(p.fov_mm[0]*.001),atol=1e-6)
        assert np.allclose(k[:,1],(y-8)/(p.fov_mm[1]*.001),atol=1e-6)
    out=acquire(p,h,Scanner())
    try:
        assert out["kspace"].shape==(1,16,16,16,1)
        assert out["epi_adc_times_s"].shape==(16,16)
        assert np.isclose(out["epi_adc_times_s"][8,8],.025)
        assert np.isfinite(out["complex_image"]).all()
        assert np.any(np.abs(out["kspace"])>0)
    finally:out.close()


def test_configuration_roundtrip(tmp_path):
    p=protocol_preset("QSM",7.)
    h=Hardware(b0_t=7.,simulation_engine="Bloch",b0_x_ppm=.4,shim_mode="Second order",ghost_deg=20.)
    source=tmp_path/"source.nii";source.touch()
    spec={"kind":"volume","path":str(source),"frame":None,"relaxation_s":[1.65,.065,.025]}
    view={"slices":{"0":3.},"pulseq":{"source":"example","blocks":[]}}
    path=tmp_path/"session.json"
    write_session(path,p,h,spec,view,"QSM",False)
    p2,h2,s2,v2,n,auto=read_session(path)
    assert p2==p and h2==h and s2["path"]==str(source.resolve()) and s2["relaxation_s"]==spec["relaxation_s"]
    assert v2==view and n=="QSM" and not auto
    source.unlink()
    with pytest.raises(FileNotFoundError):read_session(path)


def test_legacy_sequence_files():
    from pathlib import Path
    p=load_protocol(Path(__file__).resolve().parents[1]/"protocols"/"ME_GRE_3echo.json")
    assert p.family=="GRE" and p.te_ms==(10.,14.,18.)


def test_pulseq_fid_raw_stream(tmp_path):
    pp=pytest.importorskip("pypulseq")
    from mri_twin.pulseq_adapter import simulate_pulseq
    h=Hardware(simulation_engine="Bloch",supersampling=1,uniform_b0_offset_hz=25.)
    p=Protocol(matrix=(4,4,2),fov_mm=(40.,40.,20.))
    s=Scanner(phantom=WaterSphere(radius_m=.001))
    sys=pp.Opts(gamma=h.gamma_hz_t,max_grad=80,grad_unit="mT/m",max_slew=200,slew_unit="T/m/s")
    seq=pp.Sequence(system=sys)
    seq.add_block(pp.make_block_pulse(flip_angle=np.deg2rad(15.),duration=.001,system=sys,use="excitation"))
    seq.add_block(pp.make_delay(.002))
    seq.add_block(pp.make_adc(num_samples=16,dwell=.0001,system=sys))
    path=tmp_path/"fid.seq";seq.write(str(path))
    folder=tmp_path/"raw"
    simulate_pulseq(path,folder,p,h,s)
    raw=np.load(folder/"raw_adc.npy")
    assert raw.shape==(16,16)
    assert np.abs(raw[0,0])>0
    assert np.allclose(raw[0,1]/raw[0,0],np.exp(-.0001/s.phantom.t2_s-2j*np.pi*25*.0001),atol=1e-4)
    assert json.loads((folder/"metadata.json").read_text())["spin_count"]==1
