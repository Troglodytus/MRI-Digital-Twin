"""Coordinate navigation shared by orthogonal acquisition panes.

Arrays use scanner x,y,z indices; displayed data are transposed to row v,
column u. Drag changes the two in-plane indices; scroll changes the normal.
"""
import math

PLANES={"Axial":(2,0,1),"Sagittal":(0,1,2),"Coronal":(1,0,2)}


def move_crosshair(voxel,shape,plane,x,y):
    if not math.isfinite(x) or not math.isfinite(y):return voxel
    _,u,v=plane
    loc=list(voxel)
    loc[u]=max(0,min(shape[u]-1,math.floor(x+.5)))
    loc[v]=max(0,min(shape[v]-1,math.floor(y+.5)))
    return tuple(loc)


def step_slice(voxel,shape,plane,step):
    axis=plane[0];loc=list(voxel)
    loc[axis]=max(0,min(shape[axis]-1,loc[axis]+int(step)))
    return tuple(loc)


def is_drag(x0,y0,x,y,threshold=4):
    return (x-x0)**2+(y-y0)**2>=threshold**2
