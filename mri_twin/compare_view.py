"""Drag/drop comparison of completed MRI data; no intensity rescaling at acquisition."""
import numpy as np
from qtpy import QtCore,QtWidgets,QtGui
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from .scan_history import world_voxel,image_voxel,same_grid
from .view_navigation import PLANES

MIME="application/x-mri-twin-scan"
class HistoryList(QtWidgets.QListWidget):
    dragStarted=QtCore.Signal()
    def __init__(self,parent=None):
        super().__init__(parent);self.setDragEnabled(True)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.setMinimumHeight(100);self.setMaximumHeight(220)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    def startDrag(self,actions):
        item=self.currentItem()
        if item is None:return
        mime=QtCore.QMimeData();mime.setData(MIME,item.data(QtCore.Qt.ItemDataRole.UserRole).encode())
        self.dragStarted.emit()
        drag=QtGui.QDrag(self);drag.setMimeData(mime);drag.exec(QtCore.Qt.DropAction.CopyAction)

class ComparePane(QtWidgets.QWidget):
    def __init__(self,owner,side):
        super().__init__();self.owner=owner;self.side=side;self.entry=None
        self.setAcceptDrops(True)
        lay=QtWidgets.QVBoxLayout(self);lay.setContentsMargins(2,2,2,2)
        self.title=QtWidgets.QLabel(f"Drop a completed scan here ({side})");self.title.setWordWrap(True);lay.addWidget(self.title)
        self.echo=QtWidgets.QComboBox();self.echo.currentIndexChanged.connect(owner.draw);lay.addWidget(self.echo)
        self.fig=Figure(facecolor="#111923",layout="constrained");self.canvas=FigureCanvasQTAgg(self.fig)
        self.canvas.setAcceptDrops(False);lay.addWidget(self.canvas,1)
        self.canvas.mpl_connect("button_press_event",lambda e:owner.click(self,e))
        self.canvas.mpl_connect("button_release_event",lambda e:owner.release(self,e))
        self.canvas.mpl_connect("scroll_event",lambda e:owner.scroll(self,e))
        self.info=QtWidgets.QLabel();self.info.setWordWrap(True);lay.addWidget(self.info)
        self.index=None;self.ax=None
    def dragEnterEvent(self,e):
        if e.mimeData().hasFormat(MIME):e.acceptProposedAction()
    def dropEvent(self,e):
        ident=bytes(e.mimeData().data(MIME)).decode()
        if self.owner.assign(self.side,ident):e.acceptProposedAction()
    def set_entry(self,entry):
        self.entry=entry;self.echo.blockSignals(True);self.echo.clear()
        if entry:
            self.title.setText(entry.label)
            for i,te in enumerate(entry.result["te_ms"]):
                labels=entry.result.get("image_labels")
                self.echo.addItem(str(labels[i]) if labels is not None else f"TE {te:g} ms")
        else:self.title.setText(f"Drop a completed scan here ({self.side})")
        self.echo.blockSignals(False)

class Comparison(QtWidgets.QWidget):
    def __init__(self,history,parent=None):
        super().__init__(parent);self.history=history;self.world=None;self._drawing=False;self.peaks={};self.rois={};self.roi_start=None
        layout=QtWidgets.QVBoxLayout(self);bar=QtWidgets.QHBoxLayout();layout.addLayout(bar)
        self.plane=QtWidgets.QComboBox();self.plane.addItems(PLANES);bar.addWidget(self.plane)
        self.mode=QtWidgets.QComboBox();self.mode.addItems(["Magnitude","Phase","Difference (R − L)"]);bar.addWidget(self.mode)
        self.link=QtWidgets.QCheckBox("Shared intensity window");self.link.setChecked(True);bar.addWidget(self.link)
        self.win=QtWidgets.QSpinBox();self.win.setRange(1,300);self.win.setValue(100);self.win.setSuffix("%");bar.addWidget(self.win)
        bar.addStretch()
        self.roi_mode=QtWidgets.QComboBox();self.roi_mode.addItems(["Navigate","Draw ROI A","Draw ROI B","Draw noise ROI"]);bar.addWidget(self.roi_mode)
        clear=QtWidgets.QPushButton("Clear ROIs");clear.clicked.connect(self.clear_rois);bar.addWidget(clear)
        self.profile_toggle=QtWidgets.QCheckBox("Profile");bar.addWidget(self.profile_toggle)
        self.panes={s:ComparePane(self,s) for s in ("Left","Right")}
        split=QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        for pane in self.panes.values():split.addWidget(pane)
        layout.addWidget(split,1)
        self.profile_fig=Figure(facecolor="#111923",layout="constrained");self.profile_canvas=FigureCanvasQTAgg(self.profile_fig)
        self.profile_canvas.setMaximumHeight(160);layout.addWidget(self.profile_canvas);self.profile_canvas.hide()
        self.profile_toggle.toggled.connect(self.draw)
        self.note=QtWidgets.QLabel("Drag scans from the sidebar into the left and right panels. Click / scroll to navigate in physical coordinates.");self.note.setWordWrap(True);layout.addWidget(self.note)
        for w in (self.plane,self.mode):w.currentIndexChanged.connect(self.draw)
        self.link.toggled.connect(self.draw);self.win.valueChanged.connect(self.draw)
        self.draw()
    def clear_rois(self):
        self.rois.clear();self.roi_start=None;self.draw()
    def assign(self,side,ident):
        e=self.history.get(ident)
        if e is None:return False
        self.panes[side].set_entry(e);self.rois.clear()
        if self.world is None:self.world=world_voxel(e.result["affine_mm"],np.asarray(e.result["magnitude"].shape[1:])//2)
        self.draw();return True
    def remove(self,ident):
        for p in self.panes.values():
            if p.entry and p.entry.id==ident:p.set_entry(None)
        self.peaks={k:v for k,v in self.peaks.items() if k[0]!=ident}
        self.draw()
    def clear(self):
        for p in self.panes.values():p.set_entry(None)
        self.world=None;self.peaks.clear();self.rois.clear();self.draw()
    def actual_plane(self,p):
        return PLANES["Axial"] if p.entry.result["magnitude"].shape[-1]==1 else PLANES[self.plane.currentText()]
    def click(self,p,e):
        if p.entry is None or e.inaxes!=p.ax or e.xdata is None or e.ydata is None or e.button!=1:return
        if self.roi_mode.currentIndex()!=0:
            self.roi_start=(p,self.actual_plane(p),int(p.index[self.actual_plane(p)[0]]),e.xdata,e.ydata)
            return
        _,u,v=self.actual_plane(p);loc=np.array(p.index,float)
        loc[u]=e.xdata;loc[v]=e.ydata;loc=np.clip(loc,0,np.asarray(p.entry.result["magnitude"].shape[1:])-1)
        self.world=world_voxel(p.entry.result["affine_mm"],loc);self.draw()
    def release(self,p,e):
        state=self.roi_start;self.roi_start=None
        if state is None or state[0] is not p or e.inaxes is not p.ax or e.xdata is None or e.ydata is None:return
        _,plane,idx,x,y=state;axis,u,v=plane;shape=p.entry.result["magnitude"].shape[1:]
        x0,x1=sorted((int(round(x)),int(round(e.xdata))));y0,y1=sorted((int(round(y)),int(round(e.ydata))))
        x0,x1=np.clip([x0,x1],0,shape[u]-1);y0,y1=np.clip([y0,y1],0,shape[v]-1)
        if x1<=x0 or y1<=y0:return
        kind={1:"A",2:"B",3:"Noise"}.get(self.roi_mode.currentIndex())
        if kind:self.rois[kind]=(p.entry.id,plane,idx,int(x0),int(x1),int(y0),int(y1));self.draw()
    def scroll(self,p,e):
        if p.entry is None or p.index is None:return
        axis,_,_=self.actual_plane(p);loc=np.array(p.index)
        loc[axis]=np.clip(loc[axis]+int(e.step),0,p.entry.result["magnitude"].shape[axis+1]-1)
        self.world=world_voxel(p.entry.result["affine_mm"],loc);self.draw()
    def peak(self,p):
        k=(p.entry.id,p.echo.currentIndex())
        if k not in self.peaks:self.peaks[k]=max(1e-12,float(np.nanmax(p.entry.result["magnitude"][k[1]])))
        return self.peaks[k]
    def draw(self,*args):
        if self._drawing:return
        self._drawing=True
        try:
            a,b=self.panes.values();paired=a.entry is not None and b.entry is not None
            mode=self.mode.currentText()
            valid_diff=paired and same_grid(a.entry.result,b.entry.result)
            shared=max((self.peak(p) for p in self.panes.values() if p.entry),default=1.)
            profiles=[]
            for p in self.panes.values():
                p.fig.clear();ax=p.fig.add_subplot(111);p.ax=ax;ax.set_facecolor("#111923");ax.set_axis_off()
                if p.entry is None:ax.text(.5,.5,"Drop scan here",ha="center",va="center",color="#91b9ca",transform=ax.transAxes);p.info.clear();p.canvas.draw_idle();continue
                r=p.entry.result;shape=np.asarray(r["magnitude"].shape[1:])
                loc=image_voxel(r["affine_mm"],self.world)
                nearest=np.rint(loc).astype(int);p.index=np.clip(nearest,0,shape-1)
                axis,u,v=self.actual_plane(p);e=max(0,p.echo.currentIndex());idx=int(p.index[axis])
                key="phase_rad" if mode=="Phase" else "magnitude"
                im=np.take(r[key][e],idx,axis=axis).T
                if mode=="Difference (R − L)" and p.side=="Right" and valid_diff:
                    l=np.take(a.entry.result["magnitude"][max(0,a.echo.currentIndex())],idx,axis=axis).T
                    im=im-l;peak=max(1e-12,float(np.max(np.abs(im))));cmap="coolwarm";lo,hi=-peak,peak
                elif mode=="Phase":cmap="twilight";lo,hi=-np.pi,np.pi
                else:cmap="gray";lo=0;hi=(shared if self.link.isChecked() else self.peak(p))*self.win.value()/100
                spacing=np.linalg.norm(r["affine_mm"][:3,:3],axis=0)
                ax.imshow(im,origin="lower",cmap=cmap,vmin=lo,vmax=hi,aspect=spacing[v]/spacing[u],interpolation="nearest")
                in_bounds=np.all((loc>=-.5)&(loc<=shape-.5))
                if in_bounds:
                    ax.axvline(loc[u],color="#55d5e9",alpha=.7,lw=.7);ax.axhline(loc[v],color="#55d5e9",alpha=.7,lw=.7)
                    value=f" · voxel {r[key][(e,*p.index)]:.4g}"
                else:value=" · linked point outside volume"
                meta=p.entry.metadata;proto=meta["protocol"]
                roi_stats={}
                for kind,(ident,plane,ridx,x0,x1,y0,y1) in self.rois.items():
                    source=self.history.get(ident)
                    if source is None or not same_grid(source.result,r) or plane!=self.actual_plane(p) or ridx!=idx:continue
                    ax.add_patch(Rectangle((x0-.5,y0-.5),x1-x0+1,y1-y0+1,fill=False,lw=1.3,edgecolor={"A":"#ffd166","B":"#62dbbc","Noise":"#ff8fa3"}[kind]))
                    vals=np.take(r["magnitude"][e],idx,axis=axis).T[y0:y1+1,x0:x1+1]
                    roi_stats[kind]=(float(vals.mean()),float(vals.std(ddof=1)))
                roi_msg=" · ".join(f"{k} μ={m:.4g} σ={d:.3g}" for k,(m,d) in roi_stats.items())
                if "Noise" in roi_stats and roi_stats["Noise"][1]>1e-12 and "A" in roi_stats:
                    noise=roi_stats["Noise"][1];roi_msg+=f" · SNR proxy {roi_stats['A'][0]/noise:.2f}"
                    if "B" in roi_stats:roi_msg+=f" · CNR proxy {abs(roi_stats['A'][0]-roi_stats['B'][0])/noise:.2f}"
                if self.profile_toggle.isChecked():
                    row=int(p.index[v]);xx=(np.arange(im.shape[1])-p.index[u])*spacing[u]
                    profiles.append((p.side,xx,np.take(r[key][e],idx,axis=axis).T[row]))
                p.info.setText(f'{p.entry.patient} · {meta["engine"]} · {shape[0]}×{shape[1]}×{shape[2]} · FA {proto["flip_deg"]:g}° · slice {idx+1}/{shape[axis]}{value}\nScanner time {meta.get("parallel_imaging",{}).get("nominal_scan_time_s",0):.1f} s · runtime {p.entry.seconds:.1f} s'+("\n"+roi_msg if roi_msg else ""))
                p.canvas.draw_idle()
            self.profile_canvas.setVisible(self.profile_toggle.isChecked())
            if profiles:
                self.profile_fig.clear();ax=self.profile_fig.add_subplot(111);ax.set_facecolor("#111923")
                for name,x,y in profiles:ax.plot(x,y,label=name,lw=1.2)
                ax.set_xlabel("Distance from crosshair (mm)",color="#d7e4f0",fontsize=8);ax.tick_params(colors="#d7e4f0",labelsize=8);ax.legend(fontsize=8);self.profile_canvas.draw_idle()
            details=[]
            if paired:
                pa,pb=a.entry.metadata["protocol"],b.entry.metadata["protocol"]
                ha,hb=a.entry.metadata["hardware"],b.entry.metadata["hardware"]
                details=[f"{k}: {pa[k]} → {pb[k]}" for k in pa if k in pb and pa[k]!=pb[k] and k!="name"]
                details += [f"{k}: {ha[k]} → {hb[k]}" for k in ha if k in hb and ha[k]!=hb[k] and not k.startswith("pcfm_")]
                if a.entry.patient!=b.entry.patient:details.insert(0,"Different patient/phantom identifiers.")
                if not valid_diff:details.insert(0,"Different grids: physical crosshair linked; difference disabled (no implicit resampling).")
            self.note.setToolTip("; ".join(details))
            note="Changed settings: "+"; ".join(details[:8])+(" … (hover for all)" if len(details)>8 else "") if details else "Matched settings." if paired else "Drag history entries into the panels. Scroll or click for linked physical navigation."
            if self.rois:note+=" | SNR/CNR use magnitude-image background SD (comparative proxy; not calibrated MRI SNR). ROIs require the same grid/slice."
            self.note.setText(note)
        finally:self._drawing=False
