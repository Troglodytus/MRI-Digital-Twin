import numpy as np
import pytest
import nibabel as nib
import pyvista as pv
from mri_twin.importers import load_mesh, load_nifti


def test_mesh_unit_and_center(tmp_path):
    p = tmp_path / "cube.stl"
    pv.Cube(center=(5, 6, 7), x_length=2, y_length=3, z_length=4).triangulate().save(p)
    model = load_mesh(p, "cm")
    assert np.allclose(model.dataset.center, [0, 0, 0])
    assert np.allclose(np.diff(np.array(model.dataset.bounds).reshape(3, 2), axis=1).ravel(), [20, 30, 40])


def test_nifti_affine_and_voxel_order(tmp_path):
    p = tmp_path / "volume.nii.gz"
    data = np.arange(60, dtype=np.float32).reshape(3, 4, 5)
    affine = np.diag([2., 3., 4., 1.])
    affine[:3, 3] = [12, -30, 5]
    img = nib.Nifti1Image(data, affine)
    img.header.set_xyzt_units("mm")
    nib.save(img, p)
    model = load_nifti(p)
    assert np.allclose(model.original_affine_mm, affine)
    assert np.allclose(model.dataset.spacing, [2, 3, 4])
    assert np.allclose(model.dataset.center, 0)
    assert np.array_equal(model.dataset.point_data["intensity"], data.ravel(order="F"))


def test_nifti_4d_rejected(tmp_path):
    p = tmp_path / "4d.nii"
    nib.save(nib.Nifti1Image(np.ones((3, 3, 3, 2), dtype=np.float32), np.eye(4)), p)
    with pytest.raises(ValueError, match="3D"):
        load_nifti(p)
