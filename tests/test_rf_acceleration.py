import numpy as np
import pytest
from dataclasses import replace
from mri_twin.protocol import Protocol,Hardware,timing
from mri_twin.bloch import rf_operator,rf_operator_reference
from mri_twin.rf_accel import grouped_rf_operator,clear_rf_cache,rf_cache_info

@pytest.mark.parametrize("steps_us",[7.,10.,37.])
@pytest.mark.parametrize("shape",["Rectangular","Gaussian","Hamming sinc"])
def test_rf_acceleration_matches_reference(steps_us,shape):
    p=Protocol(rf_ms=1.3,flip_deg=67.,rf_shape=shape)
    h=Hardware(bloch_rf_step_us=steps_us)
    t=timing(p,h)
    args=(np.array([-1800.,-180.,0.,200.,2000.]),np.array([.7,1.,1.2,.9,1.3]),
          np.array([.25,.65,1.2,4.,2.]),np.array([.015,.035,.07,.5,.1]))
    a,b,n=rf_operator(*args,p,h,t)
    ar,br,nr=rf_operator_reference(*args,p,h,t)
    assert n==nr
    np.testing.assert_allclose(a,ar,atol=5e-5,rtol=5e-5)
    np.testing.assert_allclose(b,br,atol=5e-5,rtol=5e-5)

def test_exact_cache_and_invalidation():
    clear_rf_cache()
    p=Protocol();h=Hardware();t=timing(p,h)
    params=np.array([[0,1,1,.05],[20,.9,2,.08],[0,1,1,.05]],np.float32)
    a,b,n=grouped_rf_operator(params,p,h,t)
    aa,bb,nn=grouped_rf_operator(params[::-1],p,h,t)
    assert rf_cache_info()["hits"]==1 and n==nn
    np.testing.assert_array_equal(a,aa[::-1])
    np.testing.assert_array_equal(b,bb[::-1])
    q=replace(p,flip_deg=25.)
    grouped_rf_operator(params,q,h,timing(q,h))
    assert rf_cache_info()["misses"]==2
    clear_rf_cache()

def test_shaped_cuda_matches_reference_if_available():
    cp=pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount()<1:pytest.skip("No CUDA device")
        cp.zeros(1).sum().get()
    except Exception:pytest.skip("CUDA unavailable")
    p=Protocol(rf_ms=1.3,flip_deg=67.,rf_shape="Gaussian")
    h=Hardware();t=timing(p,h)
    args=(np.array([-600.,0.,500.]),np.array([.8,1.,1.2]),np.array([.5,1.,4.]),np.array([.03,.07,.5]))
    a,b,n=rf_operator(*args,p,h,t,cp)
    ar,br,nr=rf_operator_reference(*args,p,h,t,np)
    assert n==nr
    np.testing.assert_allclose(cp.asnumpy(a),ar,atol=8e-5,rtol=8e-5)
    np.testing.assert_allclose(cp.asnumpy(b),br,atol=8e-5,rtol=8e-5)
