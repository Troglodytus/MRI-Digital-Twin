"""Portable configuration metadata; source volumes are referenced, not embedded."""
from dataclasses import asdict,fields
from pathlib import Path
import json
from .protocol import Protocol,Hardware,validate_parameters,timing


def write_session(path,p,h,phantom,view,preset,auto_field):
    path=Path(path)
    spec=dict(phantom)
    # Prefer relative paths so moving the session and its data together works.
    if "path" in spec:
        import os
        try:spec["path"]=os.path.relpath(spec["path"],path.parent)
        except ValueError:spec["path"]=str(Path(spec["path"]).resolve())
    if "fraction_paths" in spec:
        import os
        def relative(x):
            try:return os.path.relpath(x,path.parent)
            except ValueError:return str(Path(x).resolve())
        spec["fraction_paths"]=[relative(x) for x in spec["fraction_paths"]]
    if "relaxation_sources" in spec:
        import os
        def relative_map(s):
            try:return dict(s,path=os.path.relpath(s["path"],path.parent))
            except ValueError:return dict(s,path=str(Path(s["path"]).resolve()))
        spec["relaxation_sources"]=[relative_map(s) for s in spec["relaxation_sources"]]
    doc=dict(schema=1,kind="MRI Digital Twin session",protocol=asdict(p),hardware=asdict(h),
             phantom=spec,view=view,preset=preset,auto_field=bool(auto_field))
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def read_session(path):
    path=Path(path)
    doc=json.loads(path.read_text(encoding="utf-8-sig"))
    if doc.get("schema")!=1 or doc.get("kind")!="MRI Digital Twin session":
        raise ValueError("Unsupported session format.")
    values=dict(doc["protocol"])
    for key in ("te_ms","matrix","fov_mm","center_mm"):values[key]=tuple(values[key])
    if "orientation_deg" in values:values["orientation_deg"]=tuple(values["orientation_deg"])
    p=Protocol(**values); h=Hardware(**doc["hardware"])
    validate_parameters(p); timing(p,h)
    spec=dict(doc["phantom"])
    if spec["kind"] not in ("sphere","brain","volume","mesh"):raise ValueError("Unsupported phantom source.")
    if spec["kind"] in ("volume","mesh"):
        spec["path"]=str((path.parent/spec["path"]).resolve())
        if not Path(spec["path"]).is_file():raise FileNotFoundError(f"Session phantom missing: {spec['path']}")
    if "fraction_paths" in spec:
        spec["fraction_paths"]=[str((path.parent/x).resolve()) for x in spec["fraction_paths"]]
        if any(not Path(x).is_file() for x in spec["fraction_paths"]):raise FileNotFoundError("Session tissue probability map missing.")
    if "relaxation_sources" in spec:
        spec["relaxation_sources"]=[dict(s,path=str((path.parent/s["path"]).resolve())) for s in spec["relaxation_sources"]]
        if any(not Path(s["path"]).is_file() for s in spec["relaxation_sources"]):raise FileNotFoundError("Session relaxation map missing.")
    return p,h,spec,doc["view"],doc.get("preset","ME-GRE"),bool(doc.get("auto_field",True))
