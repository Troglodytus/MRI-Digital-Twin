"""Acquisition-local coordinates anchored at the scanner-world FOV centre.

Rotations are extrinsic XYZ Euler angles in degrees; columns of R are read,
phase and slice directions in scanner coordinates. Encoding gradients stay
in the logical read/phase/slice basis; anatomy, B0 and Rx use scanner world.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from itertools import product

AXES={0:(1,2),1:(0,2),2:(0,1)}
SIGNS=np.array(list(product((-1,1),repeat=3)),float)

def rotation(p):
    return Rotation.from_euler("xyz",p.orientation_deg,degrees=True).as_matrix()

def world_points(p,xyz):
    if not any(p.orientation_deg):return xyz
    c=np.asarray(p.center_mm)
    return (np.asarray(xyz)-c)@rotation(p).T+c

def local_points(p,xyz):
    if not any(p.orientation_deg):return xyz
    c=np.asarray(p.center_mm)
    return (np.asarray(xyz)-c)@rotation(p)+c

def oriented_bounds(p,bounds):
    corners=np.array(list(product(*np.asarray(bounds))))
    q=local_points(p,corners)
    return np.column_stack((q.min(axis=0),q.max(axis=0)))

def fov_corners(p):
    return SIGNS*np.asarray(p.fov_mm)/2@rotation(p).T+np.asarray(p.center_mm)

def slice_center_projection(p):
    return float(np.asarray(p.center_mm)@rotation(p)[:,2])

def acquisition_affine(p):
    a=np.eye(4); a[:3,:3]=rotation(p)@np.diag(p.voxel_mm)
    a[:3,3]=world_points(p,np.asarray(p.center_mm)-np.asarray(p.matrix)//2*np.asarray(p.voxel_mm))
    return a

def planar_box(p,axis):
    """Project the two most visible logical axes into a localizer plane.
    Pick a stable face by the largest normal alignment."""
    u,v=AXES[axis]; r=rotation(p)
    normal=int(np.argmax(np.abs(r[axis])))
    dims=[i for i in range(3) if i!=normal]
    # Order face axes so the first is most nearly horizontal.
    if abs(r[u,dims[1]])>abs(r[u,dims[0]]):dims.reverse()
    b=r[np.ix_([u,v],dims)]
    center=np.asarray(p.center_mm)[[u,v]]
    return center,b,dims

def face_handles(p,axis):
    c,b,dims=planar_box(p,axis)
    f=np.asarray(p.fov_mm)[dims]/2
    handles={}
    for i,j in product((-1,0,1),repeat=2):
        if i or j:handles[(i,j)]=c+b@(f*[i,j])
    # Put rotation handle beyond the upper edge in the direction of local v.
    top=c+b[:,1]*f[1]
    normal=b[:,1]/max(np.linalg.norm(b[:,1]),1e-12)
    return handles,top+normal*max(8.,.12*max(f))

def edit_geometry(p,axis,point,start,mode,lock="Lock matrix"):
    """Drag from initial geometry; changes are based on physical mm, not pixels.
    An edge or corner keeps the opposite face fixed. Rotation about view normal.
    """
    from dataclasses import replace
    u,v=AXES[axis]; c,b,dims=planar_box(p,axis)
    point=np.asarray(point,float); start=np.asarray(start,float)
    if mode=="move":
        new=np.array(p.center_mm,dtype=float);new[[u,v]]+=point-start
        return replace(p,center_mm=tuple(np.clip(new,-1000,1000)))
    if mode=="rotate":
        a=start-c; z=point-c
        if np.linalg.norm(a)<1e-6 or np.linalg.norm(z)<1e-6:return p
        angle=np.arctan2(a[0]*z[1]-a[1]*z[0],a@z)
        normal=np.cross(np.eye(3)[u],np.eye(3)[v])
        r=Rotation.from_rotvec(normal*angle)*Rotation.from_matrix(rotation(p))
        return replace(p,orientation_deg=tuple(r.as_euler("xyz",degrees=True)))
    sign=np.asarray(mode,float)
    delta=np.linalg.solve(b,point-start)*sign
    f=np.asarray(p.fov_mm,float)
    old=f.copy()
    proposed=np.maximum(.1,np.minimum(1000,f[dims]+delta))
    if lock=="Lock aspect ratio":
        active=np.flatnonzero(sign); i=active[np.argmax(np.abs(delta[active]/f[np.asarray(dims)[active]]))]
        ratio=proposed[i]/f[dims[i]]
        ratio=np.clip(ratio,.1/f.min(),1000/f.max())
        f*=ratio
    else:
        for i,k in enumerate(dims):
            if sign[i]:f[k]=proposed[i]
    shift=np.zeros(3)
    for i,k in enumerate(dims):
        if sign[i]:shift[k]=sign[i]*(f[k]-old[k])/2
    center=np.asarray(p.center_mm)+rotation(p)@shift
    matrix=np.asarray(p.matrix)
    if lock=="Lock voxel size":
        matrix=np.clip(np.rint(f/np.asarray(p.voxel_mm)).astype(int),[4,4,1],512)
        if p.is_2d:matrix[2]=1
        elif matrix[2]<2:matrix[2]=2
    return replace(p,fov_mm=tuple(f),center_mm=tuple(np.clip(center,-1000,1000)),matrix=tuple(map(int,matrix)))


def slice_polygon(p,axis,coord):
    """Intersection of the actual oriented volume with a scanner plane."""
    corners=fov_corners(p);u,v=AXES[axis];pts=[]
    for i,a in enumerate(corners):
        if abs(a[axis]-coord)<1e-8:pts.append(a[[u,v]])
        for j,b in enumerate(corners):
            if j<=i or np.count_nonzero(SIGNS[i]!=SIGNS[j])!=1:continue
            if (a[axis]-coord)*(b[axis]-coord)<0:
                x=a+(b-a)*((coord-a[axis])/(b[axis]-a[axis]));pts.append(x[[u,v]])
    if len(pts)<2:return np.empty((0,2))
    arr=np.unique(np.round(pts,9),axis=0);center=arr.mean(axis=0)
    return arr[np.argsort(np.arctan2(arr[:,1]-center[1],arr[:,0]-center[0]))]
