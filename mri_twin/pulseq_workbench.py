"""PyPulseq block creator, standard file editor and raw-stream workbench."""
from pathlib import Path
import tempfile
import json
import numpy as np
from qtpy import QtCore,QtWidgets
from .pulseq_adapter import read_pulseq,compile_blocks,simulate_pulseq
from .bloch import ScanCancelled,sampling_axes
from dataclasses import replace


def make_system(h):
    import pypulseq as pp
    return pp.Opts(B0=h.b0_t,gamma=h.gamma_hz_t,max_grad=h.gradient_max_mt_m,
        grad_unit="mT/m",max_slew=h.slew_max_t_m_s,slew_unit="T/m/s")


def build_blocks(blocks,h,path):
    """Compile explicitly authored simultaneous RF/gradient/ADC blocks."""
    import pypulseq as pp
    sys=make_system(h);seq=pp.Sequence(system=sys)
    for i,b in enumerate(blocks):
        events=[]
        if b["rf_flip"]:
            kw=dict(flip_angle=np.deg2rad(b["rf_flip"]),duration=b["rf_ms"]*.001,
                delay=b["rf_delay_ms"]*.001,freq_offset=b["rf_freq_hz"],phase_offset=np.deg2rad(b["rf_phase_deg"]),
                system=sys,use=b["rf_use"])
            if b["rf_shape"]=="Sinc":
                events.append(pp.make_sinc_pulse(**kw,time_bw_product=b["tbw"],apodization=.46,return_gz=False))
            else:events.append(pp.make_block_pulse(**kw))
        for axis in "xyz":
            if b["g"+axis]:
                events.append(pp.make_trapezoid(channel=axis,amplitude=b["g"+axis]*.001*h.gamma_hz_t,
                    rise_time=b["ramp_ms"]*.001,flat_time=b["flat_ms"]*.001,fall_time=b["ramp_ms"]*.001,
                    delay=b["g_delay_ms"]*.001,system=sys))
        if b["adc_n"]:
            events.append(pp.make_adc(num_samples=int(b["adc_n"]),dwell=b["dwell_us"]*1e-6,
                delay=b["adc_delay_ms"]*.001,phase_offset=np.deg2rad(b["adc_phase_deg"]),
                freq_offset=b["adc_freq_hz"],system=sys))
        if b["duration_ms"]:events.append(pp.make_delay(b["duration_ms"]*.001))
        if not events:raise ValueError(f"Block {i+1} is empty.")
        seq.add_block(*events)
    ok,errors=seq.check_timing()
    if not ok:raise ValueError("Pulseq timing check: "+"; ".join(str(x) for x in errors[:8]))
    seq.write(str(path))
    return seq


DEFAULT_BLOCK=dict(rf_flip=0.,rf_ms=1.,rf_delay_ms=0.,rf_freq_hz=0.,rf_phase_deg=0.,
    rf_shape="Rectangular",rf_use="excitation",tbw=4.,gx=0.,gy=0.,gz=0.,ramp_ms=.2,flat_ms=1.,
    g_delay_ms=0.,adc_n=0,dwell_us=10.,adc_delay_ms=0.,adc_phase_deg=0.,adc_freq_hz=0.,duration_ms=0.)


class BlockDialog(QtWidgets.QDialog):
    def __init__(self,data,parent=None):
        super().__init__(parent);self.setWindowTitle("Edit simultaneous Pulseq events")
        self.resize(550,750);layout=QtWidgets.QVBoxLayout(self)
        w=QtWidgets.QWidget(); f=QtWidgets.QFormLayout(w); self.widgets={}
        def num(key,label,lo,hi,dec=3):
            x=QtWidgets.QDoubleSpinBox();x.setDecimals(dec);x.setRange(lo,hi);x.setValue(data[key]);f.addRow(label,x);self.widgets[key]=x
        def choice(key,label,options):
            x=QtWidgets.QComboBox();x.addItems(options);x.setCurrentText(data[key]);f.addRow(label,x);self.widgets[key]=x
        f.addRow(QtWidgets.QLabel("RF (flip = 0 disables); RF/ADC may not overlap in this simulator."))
        num("rf_flip","RF flip angle (°)",0,360);choice("rf_shape","Envelope",["Rectangular","Sinc"])
        choice("rf_use","RF use",["excitation","refocusing","inversion","saturation","preparation","other"])
        num("rf_ms","RF duration (ms)",.001,1000);num("rf_delay_ms","RF delay (ms)",0,10000)
        num("rf_freq_hz","RF offset (Hz)",-100000,100000);num("rf_phase_deg","RF phase (°)",-360,360)
        num("tbw","Sinc nominal TBW",1,12)
        f.addRow(QtWidgets.QLabel("Gradients: zero amplitude disables axis. All active axes share timing."))
        for axis in "xyz":num("g"+axis,"G"+axis+" (mT/m)",-300,300)
        num("ramp_ms","Rise/fall (ms)",.001,1000);num("flat_ms","Flat top (ms)",0,10000);num("g_delay_ms","Gradient delay (ms)",0,10000)
        f.addRow(QtWidgets.QLabel("ADC (0 samples disables). Delays are from block start."))
        num("adc_n","ADC samples",0,65536,0);num("dwell_us","ADC dwell (µs)",.1,10000)
        num("adc_delay_ms","ADC delay (ms)",0,10000);num("adc_phase_deg","ADC phase (°)",-360,360);num("adc_freq_hz","ADC offset (Hz)",-100000,100000)
        num("duration_ms","Minimum block duration / delay (ms)",0,100000)
        sc=QtWidgets.QScrollArea();sc.setWidgetResizable(True);sc.setWidget(w);layout.addWidget(sc)
        bs=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok|QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        bs.accepted.connect(self.accept);bs.rejected.connect(self.reject);layout.addWidget(bs)
    def value(self):
        return {k:(w.currentText() if isinstance(w,QtWidgets.QComboBox) else w.value()) for k,w in self.widgets.items()}


class RawWorker(QtCore.QThread):
    progress=QtCore.Signal(int); done=QtCore.Signal(str); failed=QtCore.Signal(str); cancelled=QtCore.Signal()
    def __init__(self,path,folder,p,h,s,parent=None):
        super().__init__(parent);self.args=(path,folder,p,h,s);self.last=-1
    def update(self,n):
        if self.isInterruptionRequested():raise ScanCancelled()
        if n!=self.last:self.last=n;self.progress.emit(n)
    def run(self):
        try:self.done.emit(str(simulate_pulseq(*self.args,progress=self.update)))
        except ScanCancelled:self.cancelled.emit()
        except Exception as e:self.failed.emit(str(e))


class PulseqDialog(QtWidgets.QDialog):
    def __init__(self,p,h,s,parent=None,state=None):
        super().__init__(parent); self.p=p;self.h=h;self.s=s;self.worker=None
        self.tmp=tempfile.TemporaryDirectory(prefix="mri_pulseq_");self.path=Path(self.tmp.name)/"custom.seq"
        self.blocks=[];self.setWindowTitle("Pulseq workbench — standard sequence design and raw acquisition");self.resize(1150,770)
        layout=QtWidgets.QVBoxLayout(self)
        note=QtWidgets.QLabel("Create a sequence from simultaneous event blocks, or edit/import a standard Pulseq .seq. "
            "The raw simulator follows the file's actual RF/gradient/ADC events. The console FOV/matrix set spin sampling density only; "
            "the full object is sampled in scanner coordinates. No automatic arbitrary-trajectory reconstruction.")
        note.setWordWrap(True);layout.addWidget(note)
        self.tabs=QtWidgets.QTabWidget();layout.addWidget(self.tabs,1)
        builder=QtWidgets.QWidget();bl=QtWidgets.QVBoxLayout(builder)
        bar=QtWidgets.QHBoxLayout();bl.addLayout(bar)
        def btn(l,label,fn):
            w=QtWidgets.QPushButton(label);w.clicked.connect(fn);l.addWidget(w);return w
        btn(bar,"Add block",self.add_block);btn(bar,"Edit",self.edit_block)
        btn(bar,"Delete",self.delete_block);btn(bar,"Up",lambda:self.move(-1));btn(bar,"Down",lambda:self.move(1))
        btn(bar,"Load FID example",self.demo);btn(bar,"Build Pulseq file",self.build)
        self.table=QtWidgets.QTableWidget(0,5);self.table.setHorizontalHeaderLabels(["Block","RF","Gradients","ADC","Min duration"])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.doubleClicked.connect(lambda *_:self.edit_block());bl.addWidget(self.table)
        self.tabs.addTab(builder,"Block creator")
        editor=QtWidgets.QWidget();el=QtWidgets.QVBoxLayout(editor);eb=QtWidgets.QHBoxLayout();el.addLayout(eb)
        btn(eb,"Open .seq…",self.open);btn(eb,"Save .seq as…",self.save);btn(eb,"Validate / inspect",self.inspect)
        self.text=QtWidgets.QPlainTextEdit();self.text.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        el.addWidget(self.text);self.tabs.addTab(editor,"Pulseq source")
        inspect=QtWidgets.QWidget();il=QtWidgets.QVBoxLayout(inspect)
        self.details=QtWidgets.QPlainTextEdit();self.details.setReadOnly(True);il.addWidget(self.details)
        self.tabs.addTab(inspect,"Validation / events")
        self.status=QtWidgets.QLabel("Ready. Start with a FID demo or open a Pulseq sequence.");self.status.setWordWrap(True);layout.addWidget(self.status)
        r=QtWidgets.QHBoxLayout();layout.addLayout(r);self.run_button=btn(r,"Simulate raw ADC → folder…",self.run_scan)
        self.cancel=btn(r,"Cancel scan",self.stop);self.cancel.setEnabled(False);self.progress=QtWidgets.QProgressBar();r.addWidget(self.progress)
        btn(r,"Close",self.reject)
        if state:
            self.blocks=state.get("blocks",[]);self.update_table()
            self.text.setPlainText(state.get("source",""));self.tabs.setCurrentIndex(1 if self.text.toPlainText() else 0)

    def state(self):return dict(blocks=self.blocks,source=self.text.toPlainText())

    def update_table(self):
        self.table.setRowCount(len(self.blocks))
        for i,b in enumerate(self.blocks):
            values=(str(i+1),f"{b['rf_flip']:g}° {b['rf_shape']} / {b['rf_ms']:g} ms" if b["rf_flip"] else "—",
                ", ".join(f"{a.upper()} {b['g'+a]:g}" for a in "xyz" if b["g"+a]) or "—",
                f"{b['adc_n']:g} × {b['dwell_us']:g} µs" if b["adc_n"] else "—",f"{b['duration_ms']:g} ms")
            for j,x in enumerate(values):self.table.setItem(i,j,QtWidgets.QTableWidgetItem(x))

    def add_block(self):
        d=BlockDialog(dict(DEFAULT_BLOCK),self)
        if d.exec()==QtWidgets.QDialog.DialogCode.Accepted:self.blocks.append(d.value());self.update_table()
    def edit_block(self):
        i=self.table.currentRow()
        if i<0:return
        d=BlockDialog(self.blocks[i],self)
        if d.exec()==QtWidgets.QDialog.DialogCode.Accepted:self.blocks[i]=d.value();self.update_table();self.table.selectRow(i)
    def delete_block(self):
        i=self.table.currentRow()
        if i>=0:del self.blocks[i];self.update_table()
    def move(self,delta):
        i=self.table.currentRow();j=i+delta
        if 0<=i<len(self.blocks) and 0<=j<len(self.blocks):
            self.blocks[i],self.blocks[j]=self.blocks[j],self.blocks[i];self.update_table();self.table.selectRow(j)
    def demo(self):
        self.blocks=[dict(DEFAULT_BLOCK,rf_flip=15.,rf_ms=1.),dict(DEFAULT_BLOCK,duration_ms=2.),
                     dict(DEFAULT_BLOCK,adc_n=128,dwell_us=10.),dict(DEFAULT_BLOCK,duration_ms=20.)]
        self.update_table()
    def fail(self,title,e):QtWidgets.QMessageBox.warning(self,title,str(e));self.status.setText(str(e))
    def build(self):
        try:
            if not self.blocks:raise ValueError("Add at least one event block.")
            build_blocks(self.blocks,self.h,self.path)
            self.text.setPlainText(self.path.read_text(encoding="utf-8"));self.tabs.setCurrentIndex(1);self.inspect()
        except Exception as e:self.fail("Build failed",e)
    def open(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,"Open Pulseq","","Pulseq (*.seq)")
        if not path:return
        try:
            self.path=Path(self.tmp.name)/Path(path).name
            self.text.setPlainText(Path(path).read_text(encoding="utf-8-sig"));self.tabs.setCurrentIndex(1)
            self.inspect()
        except Exception as e:self.fail("Open failed",e)
    def save(self):
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,"Save Pulseq","custom.seq","Pulseq (*.seq)")
        if path:
            try:Path(path).with_suffix(".seq").write_text(self.source_file().read_text(encoding="utf-8"),encoding="utf-8")
            except Exception as e:self.fail("Save failed",e)
    def source_file(self):
        if not self.text.toPlainText().strip():raise ValueError("Build or open a Pulseq sequence first.")
        # Edits invalidate the optional source signature. Remove it before
        # parsing, never modify the original source file.
        source=self.text.toPlainText()
        import re
        source=re.sub(r"(?ms)^\[SIGNATURE\]\s*.*?(?=^\[|\Z)","",source)
        self.path.write_text(source,encoding="utf-8")
        return self.path
    def inspect(self):
        try:
            seq,ok,errors=read_pulseq(self.source_file(),self.h)
            if not ok:raise ValueError("Pulseq timing errors:\n"+"\n".join(errors[:30]))
            blocks,n,total,energy=compile_blocks(seq,self.h)
            rows=[f"{len(blocks)} blocks • {n:,} ADC samples • {total:.6g} s",
                f"B1+rms {np.sqrt(energy/total):.4g} µT",
                "Block | absolute start ms | duration ms | events"]
            for b in blocks[:2000]:
                ev=[]
                if b["rf"] is not None:ev.append("RF")
                ev.extend(k for k,g in zip(("Gx","Gy","Gz"),b["grads"]) if np.any(g[1]))
                if b["adc"] is not None:ev.append(f"ADC({len(b['adc'][0])})")
                rows.append(f"{b['index']:6d} | {b['start']*1000:12.4f} | {b['duration']*1000:10.4f} | "+", ".join(ev))
            if len(blocks)>2000:rows.append("… remaining blocks omitted from display.")
            self.details.setPlainText("\n".join(rows));self.tabs.setCurrentIndex(2);self.status.setText("Pulseq timing and supported-event validation passed.")
            return n,total
        except Exception as e:self.fail("Validation failed",e);return None
    def run_scan(self):
        if self.worker:return
        verified=self.inspect()
        if verified is None:return
        n,total=verified
        h=replace(self.h,bloch_support="Full phantom",bloch_slice_extent=0)
        axes=sampling_axes(self.p,h,self.s)
        spins=int(np.prod([len(a) for a in axes],dtype=np.int64))*(h.bloch_isochromats if h.bloch_decay=="Isochromats (T2*)" else 1)*(3 if getattr(self.s.phantom,"heterogeneous",False) else 1)
        answer=QtWidgets.QMessageBox.question(self,"Direct raw acquisition",
            f"Up to {spins:,} spin samples × {n:,} ADC samples × {self.s.receive.channels} coils. "
            f"File duration {total:.3g} s; numerical simulation can be much longer. Continue?",
            QtWidgets.QMessageBox.StandardButton.Yes|QtWidgets.QMessageBox.StandardButton.No,QtWidgets.QMessageBox.StandardButton.No)
        if answer!=QtWidgets.QMessageBox.StandardButton.Yes:return
        parent=QtWidgets.QFileDialog.getExistingDirectory(self,"Select parent export folder")
        if not parent:return
        folder=tempfile.mkdtemp(prefix="Pulseq_acquisition_",dir=parent)
        self.worker=RawWorker(self.path,folder,self.p,self.h,self.s,self)
        self.run_button.setEnabled(False);self.cancel.setEnabled(True);self.tabs.setEnabled(False);self.progress.setValue(0)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.done.connect(lambda path:self.status.setText(f"Raw acquisition exported: {path}"))
        self.worker.failed.connect(lambda msg:self.fail("Acquisition failed",msg+"\nPartial files may exist in "+folder))
        self.worker.cancelled.connect(lambda:self.status.setText("Cancelled. Partial files may exist in "+folder))
        self.worker.finished.connect(self.finished_scan);self.worker.start()
    def stop(self):
        if self.worker:self.worker.requestInterruption();self.cancel.setEnabled(False)
    def finished_scan(self):
        w=self.worker;self.worker=None;w.deleteLater();self.tabs.setEnabled(True);self.run_button.setEnabled(True);self.cancel.setEnabled(False)
    def reject(self):
        if self.worker:self.status.setText("Cancel the acquisition before closing.");return
        super().reject()
    def closeEvent(self,event):
        if self.worker:event.ignore();self.status.setText("Cancel the acquisition before closing.")
        else:super().closeEvent(event)
