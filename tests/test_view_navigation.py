from mri_twin.view_navigation import PLANES,move_crosshair,step_slice,is_drag


def test_axial_drag_moves_sagittal_and_coronal():
    assert move_crosshair((5,6,7),(20,30,40),PLANES["Axial"],10.2,12.7)==(10,13,7)


def test_other_planes_and_clamping():
    assert move_crosshair((5,6,7),(20,30,40),PLANES["Sagittal"],14,18)==(5,14,18)
    assert move_crosshair((5,6,7),(20,30,40),PLANES["Coronal"],-10,90)==(0,6,39)
    assert step_slice((5,6,7),(20,30,40),PLANES["Sagittal"],2)==(7,6,7)
    assert step_slice((5,6,0),(20,30,1),PLANES["Axial"],1)==(5,6,0)


def test_drag_threshold():
    assert not is_drag(10,10,12,11)
    assert is_drag(10,10,14,10)
