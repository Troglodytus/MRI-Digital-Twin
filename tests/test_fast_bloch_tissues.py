import numpy as np
from dataclasses import replace
from scipy.fft import fftn
import pytest
from mri_twin.protocol import Protocol,Hardware
from mri_twin.geometry import Scanner,WaterSphere
from mri_twin.fast_bloch import lattice,readout_nodes
from mri_twin.preview import acquire,tissue_parameters
from mri_twin.pd_volume import PDVolume,discover_icbm_maps


@pytest.mark.parametrize("shape",[(7,6,3),(8,6,1)])
@pytest.mark.parametrize("k",[1,2,3])
def test_fft_lattice_matches_direct_sum(shape,k):
    p=Protocol(matrix=shape,fov_mm=(90.,80.,30.),center_mm=(4.,-7.,2.))
    d=np.array(p.voxel_mm); n=np.array(shape)
    start=np.array(p.center_mm)-n//2*d-d/2+d/(2*k)
    # Include spins outside encoded support, and multiple subvoxels.
    rng=np.random.default_rng(42)
    idx=rng.integers(-2,8,size=(31,3))
    xyz=start+idx*d/k
    a=(rng.normal(size=31)+1j*rng.normal(size=31)).astype(np.complex64)
    fine,flat,indices,phase=lattice(p,k,xyz)
    grid=np.zeros(np.prod(fine),np.complex64);np.add.at(grid,flat,a)
    actual=fftn(grid.reshape(fine))[np.ix_(*indices)]*phase
    freq=np.stack(np.meshgrid(*[(np.arange(n)-n//2)/f for n,f in zip(shape,p.fov_mm)],indexing="ij"),axis=-1)
    expected=np.sum(a*np.exp(-2j*np.pi*((freq.reshape(-1,3))@(xyz-np.array(p.center_mm)).T)),axis=-1).reshape(shape)
    assert np.allclose(actual,expected,rtol=2e-5,atol=2e-5)


def test_interpolation_nodes_and_bound():
    times=np.linspace(-.001,.001,128);rates=np.array([-20+400j,20-400j])
    nodes,bound=readout_nodes(times,rates,17)
    assert nodes[0]==0 and nodes[-1]==127
    for rate in rates:
        exact=np.exp(rate*times)
        approx=np.interp(times,times[nodes],exact[nodes])
        assert np.max(np.abs(exact-approx))/np.max(np.abs(exact))<=bound+1e-8
    assert readout_nodes(times,np.zeros(4),17)[0].size==1


def test_fast_vs_direct_steady_state():
    # Long TR and ideal reset make the transient negligible; use all ADC nodes.
    p=Protocol(matrix=(8,8,2),fov_mm=(200.,200.,200.),tr_ms=20000.,
        te_ms=(10.,14.,18.),dummy_scans=2,spoiling="Ideal transverse reset")
    s=Scanner(phantom=WaterSphere(inner_radius_m=.035))
    h=Hardware(simulation_engine="Bloch",supersampling=1,bloch_readout_nodes=17)
    a=acquire(p,h,s);b=None
    try:
        b=acquire(p,replace(h,bloch_encoding="Steady-state FFT"),s)
        err=np.linalg.norm(a["kspace"]-b["kspace"])/np.linalg.norm(a["kspace"])
        assert err<.005,err
    finally:
        if b is not None:b.close()
        a.close()


def test_tissue_contrast_from_materials():
    # Independent textbook reference for ideal 90/180 spin echo.
    t=tissue_parameters(Scanner(phantom=WaterSphere(kind="brain")),Hardware(tissue_defaults="Fixed 3T"))
    wm=next(x for x in t if x["label"]==4);gm=next(x for x in t if x["label"]==3)
    csf=dict(pd=1.,t1_s=4.,t2_s=2.)
    def s(q,tr,te):return q["pd"]*(1-np.exp(-tr/q["t1_s"]))*np.exp(-te/q["t2_s"])
    assert s(wm,.6,.012)>s(gm,.6,.012)>s(csf,.6,.012)
    assert s(csf,4.,.09)>s(gm,4.,.09)>s(wm,4.,.09)


def test_icbm_fraction_sampling(tmp_path):
    # Real loader test using synthetic aligned probability NIfTI.
    nib=pytest.importorskip("nibabel")
    pytest.importorskip("pyvista")
    from mri_twin.importers import load_nifti
    stem="mni_icbm152_{}_tal_nlin_sym_09a.nii"
    shape=(5,5,5); affine=np.diag([2.,2.,2.,1.])
    for name,value in [("pd",1.),("csf",.2),("gm",.3),("wm",.5)]:
        nib.save(nib.Nifti1Image(np.full(shape,value,np.float32),affine),tmp_path/stem.format(name))
    path=tmp_path/stem.format("pd")
    model=load_nifti(path)
    q=PDVolume.from_model(model,1.2,.08,.05).with_tissue_maps(model,discover_icbm_maps(path))
    assert q.heterogeneous
    assert np.allclose(q.fractions_at(np.array([[0,0,0]])),[[.2,.3,.5]])
    assert np.allclose(q.pd_at(np.array([[0,0,0]])),.2+.3*.82+.5*.70)
    p=Protocol(matrix=(8,8,1),fov_mm=(20.,20.,2.))
    h=Hardware(simulation_engine="Bloch",bloch_encoding="Steady-state FFT",supersampling=1)
    result=acquire(p,h,Scanner(phantom=q))
    try:
        assert np.allclose(result["tissue_fractions"][:,4,4,0],[.2,.3,.5])
        assert np.allclose(result["relative_pd_map"][4,4,0],.2+.3*.82+.5*.70)
        assert np.isfinite(result["magnitude"]).all()
    finally:result.close()
