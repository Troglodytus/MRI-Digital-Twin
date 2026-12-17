import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from mri_twin.protocol import Protocol,Hardware
from mri_twin.presets import protocol_preset
from mri_twin.sequence_plot import sequence_view,draw_sequence,_waveform

def test_gradient_baseline_and_units():
    x,y=_waveform([(0.,.001,.002,.003,.02),(.004,.005,.006,.007,-.01)],.008)
    assert np.allclose(x,[0,1,2,3,4,5,6,7,8])
    assert np.allclose(y,[0,20,20,0,0,-10,-10,0,0])

def test_gre_waveform_uses_compiled_events():
    p=Protocol(matrix=(16,16,8));h=Hardware()
    for line in (0,1,2):
        view=sequence_view(p,h,"Full TR",line)
        fig=Figure(figsize=(9,5));cv=FigureCanvasAgg(fig)
        rows=draw_sequence(fig,p,view);cv.draw()
        adc=[row for row in rows if row[0]=="ADC"]
        assert len(fig.axes)==5 and len(adc)==len(p.te_ms)
        np.testing.assert_allclose([r[1] for r in adc],[x[0]*1000 for x in view["t"]["adc"]])
        assert fig.axes[-1].get_xlim()[1]>=p.tr_ms-1e-8

def test_mp2rage_cycle_and_inv2():
    p=protocol_preset("MP2RAGE",3.);h=Hardware()
    fig=Figure(figsize=(9,5));cv=FigureCanvasAgg(fig)
    view=sequence_view(p,h,"MP2RAGE cycle")
    rows=draw_sequence(fig,p,view);cv.draw()
    assert [r[0] for r in rows]==["Inversion","INV1 train","INV2 train"]
    view=sequence_view(p,h,"INV2 kernel")
    assert view["p"].flip_deg==p.mp_flip2_deg
    assert len(draw_sequence(fig,p,view))>3
