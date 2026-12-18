from dataclasses import replace
import json
import numpy as np
from mri_twin.planning_geometry import (world_points,local_points,rotation,acquisition_affine,
    fov_corners,face_handles,edit_geometry,slice_polygon)
from mri_twin.protocol import Protocol,Hardware,save_protocol,load_protocol,timing
from mri_twin.preview import acquire
from mri_twin.geometry import Scanner
from mri_twin.localizer import scout_protocols,scout_hardware
from mri_twin.pcfm_assist import AI_ENGINE,PCFMAssist,forecast_factor,preview_protocol
from mri_twin.scan_history import ScanHistory,image_voxel,world_voxel,same_grid

def test_oblique_geometry_and_schema(tmp_path):
    p=Protocol(matrix=(16,18,8),fov_mm=(140,170,100),center_mm=(8,-4,11),orientation_deg=(15,20,-7))
    x=np.array([[0,15,20],[1,2,3]])
    assert np.allclose(local_points(p,world_points(p,x)),x)
    a=acquisition_affine(p)
    assert np.allclose(world_voxel(a,np.array(p.matrix)//2),p.center_mm)
    assert np.allclose(image_voxel(a,p.center_mm),np.array(p.matrix)//2)
    assert np.allclose(np.linalg.det(rotation(p)),1)
    assert len(slice_polygon(p,2,11))>=4
    path=tmp_path/"p.json";save_protocol(path,p);assert load_protocol(path)==p
    doc=json.loads(path.read_text());doc["schema"]=6;doc["protocol"].pop("orientation_deg");path.write_text(json.dumps(doc))
    assert load_protocol(path).orientation_deg==(0.,0.,0.)

def test_drag_translate_resize_and_rotation():
    p=Protocol(matrix=(100,120,1),fov_mm=(100,120,5),center_mm=(5,10,12))
    q=edit_geometry(p,2,[10,20],[0,0],"move")
    assert q.center_mm==(15.,30.,12.)
    handles,rot=face_handles(p,2);start=handles[(1,0)]
    q=edit_geometry(p,2,start+[20,0],start,(1,0),"Lock voxel size")
    assert q.fov_mm==(120.,120.,5.)
    assert q.matrix==(120,120,1)
    assert q.center_mm==(15.,10.,12.)
    assert np.isclose(np.min(fov_corners(q)[:,0]),np.min(fov_corners(p)[:,0]))
    q=edit_geometry(p,2,[p.center_mm[0]-30,p.center_mm[1]],rot,"rotate")
    assert np.isclose(abs(q.orientation_deg[2]),90)

def test_scout_and_rotated_physical_sampling():
    h=scout_hardware(Hardware(fft_backend="CPU"))
    bounds=np.array([[-80,80]]*3)
    for axis,p in scout_protocols(bounds,10,h):
        assert not timing(p,h)["errors"]
        assert np.isclose(abs(rotation(p)[axis,2]),1)
        p=replace(p,matrix=(12,12,1))
        out=acquire(p,h)
        try:
            assert out["magnitude"].max()>0
            assert np.allclose(out["affine_mm"],acquisition_affine(p))
        finally:out.close()

def test_rotated_b0_map_uses_world_coordinates():
    p=Protocol(matrix=(12,12,1),fov_mm=(160,160,8),orientation_deg=(0,0,90),
               tr_ms=45,te_ms=(9,),rf_ms=2,flip_deg=15,readout="Monopolar")
    h=replace(scout_hardware(Hardware()),b0_x_ppm=.2)
    r=acquire(p,h)
    try:
        # logical y direction rotates into negative scanner x.
        assert r["b0_pre_hz"][6,2,0]>r["b0_pre_hz"][6,10,0]
        assert np.isclose(r["b0_pre_hz"][6,6,0],0,atol=1e-4)
    finally:r.close()

class ExactPredictor:
    def forecast(self,history,prediction_length,graph):
        # Extrapolate a known geometric sequence from a precession trace.
        z=history[0].astype(complex)+1j*history[1]
        rate=z[-1]/z[-2];y=z[-1]*rate**np.arange(1,prediction_length+1)
        return np.stack((y.real,y.imag))
class BadPredictor:
    def forecast(self,*a,**kw):return np.zeros((2,32))

def test_pcfm_acceptance_and_rejection():
    ratio,err=forecast_factor(ExactPredictor(),.08,13,.02)
    assert abs(ratio-1)<.001 and err<.002
    ratio,err=forecast_factor(BadPredictor(),.08,13,.02)
    assert ratio is None and err>.002
    h=Hardware(simulation_engine=AI_ENGINE)
    x=np.ones((1,5),np.complex64)
    assist=PCFMAssist(h,ExactPredictor())
    out=assist.apply(x.copy(),np.full(5,.08),np.full(5,13),[.02])
    assert np.allclose(x,out,atol=.001) and assist.metadata()["accepted"]==1
    assist=PCFMAssist(h,BadPredictor())
    assert np.array_equal(assist.apply(x.copy(),np.full(5,.08),np.full(5,13),[.02]),x)
    assert assist.metadata()["rejected"]==1

def test_ai_preview_fallback_and_metadata(monkeypatch):
    monkeypatch.delenv("MRI_TWIN_PCFM_CODE",raising=False);monkeypatch.delenv("MRI_TWIN_PCFM_CHECKPOINT",raising=False)
    p=Protocol(matrix=(24,24,8),fov_mm=(180,180,120),readout="Monopolar",tr_ms=35,te_ms=(8,))
    h=Hardware(simulation_engine=AI_ENGINE,bloch_encoding="Steady-state FFT",ai_preview_matrix=16,supersampling=2)
    out=acquire(p,h);r=acquire(preview_protocol(p,16),replace(h,simulation_engine="Bloch",supersampling=1))
    try:
        m=json.loads(str(out["metadata"]))
        assert m["ai_assisted"]["matrix_reduced"]
        assert m["ai_assisted"]["accepted"]==0 and m["ai_assisted"]["status"]=="physics-only fallback"
        assert m["ai_assisted"]["requested_supersampling"]==2
        assert np.allclose(out["complex_image"],r["complex_image"])
        assert same_grid(out,r)
    finally:out.close();r.close()

def test_recent_scan_ownership():
    p=Protocol(matrix=(8,8,2),te_ms=(8,),tr_ms=30)
    a=acquire(p,Hardware(supersampling=1));b=acquire(p,Hardware(supersampling=1))
    history=ScanHistory(limit=1)
    e,old=history.add(a,1,"case");assert not old
    f,old=history.add(b,2,"case");assert old==[e] and history.get(f.id) is f
    old[0].result.close();assert "magnitude" in b
    history.close();assert not b

def test_parameter_intervention_masks_future():
    from mri_twin.pcfm_benchmark import sweep_reference,evaluate
    controls,truth,seconds=sweep_reference()
    assert controls.shape==(3,128) and truth.shape==(3,128)
    assert np.isfinite(truth).all() and seconds>=0
    class TestModel:
        def what_if(self,window,context_length,masked_nodes,graph,glue):
            assert context_length==96 and masked_nodes==[3,4] and not glue
            assert np.all(window[3:,96:]==0)
            return window
    report=evaluate(TestModel(),controls,truth)
    assert set(report)=={"WM","GM","CSF"} and all(not x["passes_pilot_gate"] for x in report.values())
