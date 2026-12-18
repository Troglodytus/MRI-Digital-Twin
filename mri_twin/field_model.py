"""Controlled B0/B1 field errors and ideal least-squares active shimming.

Coefficients are ppm at 80 mm from isocentre; maps are Hz relative to the
selected nucleus's nominal Larmor frequency. No susceptibility or coil-current solver.
"""
import numpy as np
from .planning_geometry import world_points


def basis(x,y,z):
    return [np.ones_like(x+y+z), x, y, z, z*z-(x*x+y*y)/2, x*y,
            x*z, y*z, x*x-y*y]


def maps_at(xyz_mm,h,fit=None):
    x,y,z=np.moveaxis(np.asarray(xyz_mm,dtype=np.float32)/80.,-1,0)
    b=basis(x,y,z)
    scale=h.larmor_hz*1e-6
    pre=(h.uniform_b0_offset_hz+scale*(h.b0_x_ppm*x+h.b0_y_ppm*y+h.b0_z_ppm*z+
          h.b0_z2_ppm*b[4]+h.b0_xy_ppm*b[5]+h.b0_local_ppm*np.exp(-((x-.25)**2+(y+.2)**2+(z-.15)**2)/.14)))
    manual=scale*(h.shim_zero_ppm+h.shim_x_ppm*x+h.shim_y_ppm*y+h.shim_z_ppm*z+
                 h.shim_z2_ppm*b[4]+h.shim_xy_ppm*b[5])
    post=pre+manual
    if fit is not None:
        for i,k in enumerate(fit):post=post+scale*k*b[i]
    b1=np.maximum(0.,h.b1_scale*(1+h.b1_x_pct*.01*x))
    return pre.astype(np.float32),post.astype(np.float32),b1.astype(np.float32)


def shim_fit(p,h,phantom):
    # Uniformly sampled object in prescribed ROI. Thin slabs use multiple z
    # samples even if there is just one encoded slice.
    axes=[np.linspace(c-f/2,c+f/2,25 if i<2 or not p.is_2d else 5)
          for i,(c,f) in enumerate(zip(p.center_mm,p.fov_mm))]
    xyz=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1)
    xyz=world_points(p,xyz)
    roi=phantom.tissue_labels(xyz*1e-3)>0
    pts=xyz[roi]
    if not len(pts):raise ValueError("No phantom tissue in prescribed shim ROI.")
    pre,manual,_=maps_at(pts,h)
    n={"Off":0,"First order":4,"Second order":9}[h.shim_mode]
    fit=np.zeros(n)
    if n:
        x,y,z=(pts/80).T
        a=np.column_stack(basis(x,y,z)[:n])
        # Solve in ppm; regularization suppresses weakly constrained thin-slice
        # shim modes. Ideal independent harmonic channels, not actual shim coils.
        reg=1e-4*np.sqrt(len(pts))
        fit=np.linalg.lstsq(np.vstack([a,reg*np.eye(n)]),
            np.concatenate([-manual/(h.larmor_hz*1e-6),np.zeros(n)]),rcond=None)[0]
    _,post,_=maps_at(pts,h,fit)
    stats=dict(pre_mean_hz=float(np.mean(pre)),post_mean_hz=float(np.mean(post)),
        pre_std_hz=float(np.std(pre)),post_std_hz=float(np.std(post)),
        pre_rms_hz=float(np.sqrt(np.mean(pre**2))),post_rms_hz=float(np.sqrt(np.mean(post**2))),
        auto_coefficients_ppm=fit.tolist(),roi_samples=int(len(pts)))
    return fit,stats
