"""Ownership and physical navigation of completed disk-backed acquisitions."""
from dataclasses import dataclass
import json
import numpy as np
from uuid import uuid4

@dataclass
class ScanEntry:
    id: str
    label: str
    result: object
    metadata: dict
    seconds: float
    patient: str

class ScanHistory:
    def __init__(self,limit=6):
        self.limit=limit;self.entries=[];self.serial=0
    def add(self,result,seconds,patient):
        m=json.loads(str(result["metadata"]));p=m["protocol"]
        self.serial+=1
        entry=ScanEntry(uuid4().hex,f'#{self.serial} · {p["name"]} · FA {p["flip_deg"]:g}° · TR {p["tr_ms"]:g} / TE {"/".join(f"{e:g}" for e in p["te_ms"])} ms',result,m,seconds,patient)
        self.entries.insert(0,entry)
        evicted=self.entries[self.limit:];self.entries=self.entries[:self.limit]
        return entry,evicted
    def get(self,id):
        return next((e for e in self.entries if e.id==id),None)
    def close(self):
        for e in self.entries:e.result.close()
        self.entries.clear()

def world_voxel(affine,voxel):
    return np.asarray(affine)[:3,:3]@np.asarray(voxel)+np.asarray(affine)[:3,3]

def image_voxel(affine,world):
    return np.linalg.solve(np.asarray(affine)[:3,:3],np.asarray(world)-np.asarray(affine)[:3,3])

def same_grid(a,b):
    return a["magnitude"].shape[1:]==b["magnitude"].shape[1:] and np.allclose(a["affine_mm"],b["affine_mm"],atol=1e-5)
