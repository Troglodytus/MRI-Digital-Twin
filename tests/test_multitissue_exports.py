import json
import numpy as np
from mri_twin.geometry import Scanner, WaterSphere
from mri_twin.protocol import Protocol, Hardware
from mri_twin.preview import acquire, tissue_parameters, tissue_signal, resource_estimate
from mri_twin.exports import export_selected


def test_tissue_labels_and_signal():
    s=Scanner(phantom=WaterSphere(inner_radius_m=.035))
    assert s.phantom.tissue_labels(np.array([[0,0,0],[.05,0,0],[.09,0,0]])).tolist()==[2,1,0]
    p=Protocol(); h=Hardware()
    water,fat=tissue_parameters(s,h)
    assert np.isclose(fat["offset_hz"],-3.4e-6*h.larmor_hz)
    for tissue in (water,fat):
        a,b=tissue_signal(p,tissue,np.array([.010,.018]))
        assert np.isclose(abs(b/a),np.exp(-.008/tissue["t2star_s"]))
        assert np.isclose(np.angle(b/a),np.angle(np.exp(-2j*np.pi*tissue["offset_hz"]*.008)))
    assert np.isclose(abs(tissue_signal(p,fat,.018)/tissue_signal(p,fat,.010)),np.exp(-.008/.035))
    assert tissue_parameters(s,Hardware(b0_t=7))[1]["offset_hz"] < fat["offset_hz"]


def test_two_tissue_preview_and_selective_export(tmp_path):
    p=Protocol(matrix=(16,16,16)); h=Hardware()
    s=Scanner(phantom=WaterSphere(inner_radius_m=.035))
    result=acquire(p,h,s)
    try:
        assert isinstance(result["kspace"],np.memmap)
        assert result["kspace"].shape==(3,16,16,16,16)
        assert result["tissue_labels"][8,8,8]==2
        assert np.isfinite(result["complex_image"]).all()
        assert not np.allclose(result["complex_image"][0],result["complex_image"][2])
        assert np.any(np.abs(result["receive_sensitivity"][:,0,0,0])>0)
        export_selected(tmp_path,result,["magnitude","echo_rss_magnitude","receive_phase"])
        assert np.array_equal(np.load(tmp_path/"magnitude.npy"),result["magnitude"])
        assert np.allclose(np.load(tmp_path/"echo_rss_magnitude.npy"),np.sqrt(np.sum(result["magnitude"]**2,axis=0)))
        assert np.allclose(np.load(tmp_path/"receive_phase.npy"),np.angle(result["receive_sensitivity"]))
        assert not (tmp_path/"kspace.npy").exists()
        assert json.loads((tmp_path/"metadata.json").read_text())["tissues"][1]["name"]=="fat-like"
    finally:
        result.close()


def test_resource_estimate_large_matrix():
    s=Scanner()
    small=resource_estimate(Protocol(matrix=(64,64,64)),s)
    large=resource_estimate(Protocol(matrix=(128,128,128)),s)
    assert large[0]==8*small[0]
    assert large[1]>small[1]
