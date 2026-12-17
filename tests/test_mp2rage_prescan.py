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

def test_partition_interpolation_bound():
    from mri_twin.mp2rage import partition_basis,partition_signal
    t1=np.array([.25,.65,1.,4.]);flip=np.deg2rad(5)
    a=(np.exp(-.007/t1)*np.cos(flip)).astype(np.float32)
    b=(1-np.exp(-.007/t1)).astype(np.float32)
    c=(a,b,np.array([-.8,-.4,.1,.7],np.float32),np.full(4,np.sin(flip),np.complex64),np.zeros(4,np.complex64))
    for n in (4,64,100,224):
        nodes,w,bound=partition_basis(n,[c])
        z=c[2].copy(); ref=[]
        for j in range(n):
            ref.append(c[3]*z+c[4]);z=c[0]*z+c[1]
        exact=np.stack([partition_signal(c,j) for j in range(n)])
        np.testing.assert_allclose(exact,ref,atol=2e-6)
        assert np.max(np.abs(w@exact[nodes]-exact))<=bound+2e-6
        if n>=64:assert len(nodes)<n//2

def test_partition_interpolation_nonpositive_fallback():
    from mri_twin.mp2rage import partition_basis
    a=np.array([-.5,.9]);z=np.zeros(2);c=(a,z,z,z.astype(complex),z.astype(complex))
    nodes,w,bound=partition_basis(10,[c])
    assert np.array_equal(nodes,np.arange(10))
    assert np.array_equal(w,np.eye(10))
    assert bound==0

def test_mp2rage_fft_against_explicit_encoding():
    from mri_twin.mp2rage import cycle_signal,encode_mp2rage,mp_timing
    from mri_twin.bloch import spin_chunks
    from mri_twin.preview import tissue_parameters,loop_field
    from mri_twin.field_model import shim_fit
    p=replace(protocol_preset("MP2RAGE",3.),matrix=(6,6,5),fov_mm=(180.,180.,180.))
    h=Hardware(simulation_engine="Bloch",bloch_encoding="Steady-state FFT",supersampling=1,bloch_readout_nodes=17)
    s=Scanner();tissues=tissue_parameters(s,h);fit,_=shim_fit(p,h,s.phantom)
    out=acquire(p,h,s)
    try:
        nx,ny,nz=p.matrix;scale=float(out["receive_scale_t_per_a"])
        expected=np.zeros((2,nx,ny,nz),complex)
        kx=(np.arange(nx)-nx//2)/p.fov_mm[0]
        ky=(np.arange(ny)-ny//2)/p.fov_mm[1]
        kz=(np.arange(nz)-nz//2)/p.fov_mm[2]
        dt=(np.arange(nx)-nx//2)*mp_timing(p,h)["dwell_s"]
        loop=s.receive.loops()[0]
        for group in spin_chunks(p,h,s,tissues,fit):
            if group is None:continue
            xyz,density,t1,t2,df,b1=group
            points=xyz*.001
            d=points-np.asarray(loop.center_m);normal=np.asarray(loop.normal)
            zz=d@normal;rho=np.linalg.norm(d-zz[:,None]*normal,axis=1)
            valid=np.hypot(rho-loop.radius_m,zz)>.0012
            field=loop_field(points[valid],loop)
            coil=np.zeros(len(points),complex)
            coil[valid]=(field[:,0]-1j*field[:,1])/(2*scale)*density[valid]
            amplitude=cycle_signal(p,h,group,np)
            for x in range(nx):
                for y in range(ny):
                    for z in range(nz):
                        phase=np.exp(-2j*np.pi*((xyz-np.asarray(p.center_mm))@np.array([kx[x],ky[y],kz[z]])))
                        w=coil*phase*np.exp((-1/t2-2j*np.pi*df)*dt[x])
                        expected[:,x,y,z]+=amplitude[:,z]@w
        err=np.linalg.norm(out["kspace"][:,0]-expected)/np.linalg.norm(expected)
        assert err<.01,err
    finally:out.close()
