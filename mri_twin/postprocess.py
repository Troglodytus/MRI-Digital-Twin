"""Export simulated multi-echo data and call independently installed reconstruction tools."""
from pathlib import Path
import json, tempfile, shutil
import numpy as np

def prepare(result,folder,flip_phase=True):
    import nibabel as nib
    meta=json.loads(str(result["metadata"]))
    te=np.asarray(result["te_ms"])
    if meta["protocol"]["family"]!="GRE" or len(te)<2 or np.any(np.diff(te)<=0):raise ValueError("Multi-echo GRE required.")
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    affine=result["affine_mm"]
    def write(path,a):
        img=nib.Nifti1Image(np.asarray(a,dtype=np.float32),affine)
        img.header.set_xyzt_units("mm");nib.save(img,path)
    mag=result["magnitude"];phase=result["phase_rad"];sign=-1 if flip_phase else 1
    write(folder/"mag.nii",np.moveaxis(mag,0,-1));write(folder/"phase.nii",sign*np.moveaxis(phase,0,-1))
    bids=folder/"bids";anat=bids/"sub-sim"/"anat";anat.mkdir(parents=True,exist_ok=True)
    (bids/"dataset_description.json").write_text(json.dumps(dict(Name="MRI Digital Twin synthetic GRE",BIDSVersion="1.9.0")))
    for e,t in enumerate(te):
        for part,a in (("mag",mag[e]),("phase",sign*phase[e])):
            name=f"sub-sim_acq-gre_echo-{e+1}_part-{part}_MEGRE"
            write(anat/(name+".nii"),a)
            (anat/(name+".json")).write_text(json.dumps(dict(EchoTime=float(t)*.001,MagneticFieldStrength=meta["hardware"]["b0_t"],Units="rad" if part=="phase" else "arbitrary")))
    (folder/"simulation_metadata.json").write_text(json.dumps(dict(phase_sign_multiplier=sign,source=meta),indent=2))
    return folder

def import_map(result,path,key):
    import nibabel as nib
    img=nib.load(str(path)); data=np.asarray(img.dataobj,dtype=np.float32)
    if data.shape!=result["magnitude"].shape[1:] or not np.allclose(img.affine,result["affine_mm"],atol=1e-3):
        raise ValueError("Output grid differs from simulation. Register/resample explicitly before import.")
    if not np.isfinite(data).all():raise ValueError("Output map contains nonfinite values.")
    if key in result:result[key][:]=data
    else:result.allocate(key,data.shape,np.float32)[:]=data

from qtpy import QtCore,QtWidgets
class ProcessingDialog(QtWidgets.QDialog):
    def __init__(self,result,parent=None):
        super().__init__(parent);self.result=result;self.folder=None;self.process=None
        self.setWindowTitle("ME-GRE reconstruction: CLEAR-SWI / QSMxT");self.resize(720,460)
        layout=QtWidgets.QVBoxLayout(self)
        note=QtWidgets.QLabel("Prepare NIfTI and BIDS inputs, then launch installed CLEAR-SWI or QSMxT v9. These are external research tools; installation is separate. QSM phase sign must be verified with a known susceptibility phantom. No susceptibility sources are simulated automatically.")
        note.setWordWrap(True);layout.addWidget(note)
        self.flip=QtWidgets.QCheckBox("Negate simulated phase (Mx+iMy negative-frequency convention)");self.flip.setChecked(True);layout.addWidget(self.flip)
        self.location=QtWidgets.QLabel("No inputs prepared");self.location.setWordWrap(True);layout.addWidget(self.location)
        self.buttons=[]
        for title,fn in (("Prepare inputs in folder…",self.prepare),("Run CLEAR-SWI executable…",lambda:self.run("swi")),("Run QSMxT v9 executable…",lambda:self.run("qsm")),("Import SWI NIfTI…",lambda:self.load("clearswi")),("Import QSM NIfTI (ppm)…",lambda:self.load("qsm_ppm"))):
            b=QtWidgets.QPushButton(title);b.clicked.connect(fn);layout.addWidget(b);self.buttons.append(b)
        self.log=QtWidgets.QPlainTextEdit();self.log.setReadOnly(True);layout.addWidget(self.log)
        close=QtWidgets.QPushButton("Close");close.clicked.connect(self.reject);layout.addWidget(close)
    def prepare(self):
        parent=QtWidgets.QFileDialog.getExistingDirectory(self,"Select output parent")
        if not parent:return
        try:
            self.folder=prepare(self.result,tempfile.mkdtemp(prefix="MRI_recon_",dir=parent),self.flip.isChecked())
            self.location.setText(str(self.folder))
        except Exception as e:self.folder=None;self.log.appendPlainText(str(e))
    def run(self,kind):
        if self.process is not None:return
        if self.folder is None:self.prepare()
        if self.folder is None:return
        default="clearswi" if kind=="swi" else "qsmxt"
        exe,ok=QtWidgets.QInputDialog.getText(self,"Installed executable","Executable name or full path",text=shutil.which(default) or default)
        if not ok or not exe.strip():return
        f=self.folder
        if kind=="swi":
            args=["-m",str(f/"mag.nii"),"-p",str(f/"phase.nii"),"-t",json.dumps(self.result["te_ms"].tolist(),separators=(",",":")),"-o",str(f/"clearswi.nii"),"--no-phase-rescale"]
        else:args=["run",str(f/"bids"),str(f/"qsm_output")]
        self.process=QtCore.QProcess(self);self.process.setProcessChannelMode(QtCore.QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(lambda:self.log.appendPlainText(bytes(self.process.readAllStandardOutput()).decode(errors="replace")))
        self.process.finished.connect(lambda code,status:self.finished(code))
        self.process.errorOccurred.connect(lambda _:self.failed())
        for b in self.buttons:b.setEnabled(False)
        self.process.start(exe.strip(),args)
    def failed(self):
        if self.process is not None:
            self.log.appendPlainText(self.process.errorString());self.finished(-1)
    def finished(self,code):
        if self.process is None:return
        self.log.appendPlainText(f"Exit code {code}. Outputs remain in {self.folder}. Import the desired NIfTI using the buttons above.")
        p=self.process;self.process=None;p.deleteLater()
        for b in self.buttons:b.setEnabled(True)
    def load(self,key):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,"Select reconstructed NIfTI",str(self.folder or ""),"NIfTI (*.nii *.nii.gz)")
        if path:
            try:import_map(self.result,path,key);self.log.appendPlainText("Imported "+path)
            except Exception as e:self.log.appendPlainText(str(e))
    def reject(self):
        if self.process is not None:
            ans=QtWidgets.QMessageBox.question(self,"Process running","Terminate the external process and close?")
            if ans!=QtWidgets.QMessageBox.StandardButton.Yes:return
            self.process.kill();self.process.waitForFinished(3000)
        super().reject()
