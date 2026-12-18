"""Scanner console: planning, protocol editing and reference GRE preview."""
import sys
import json
import tempfile
import time
from dataclasses import asdict
from dataclasses import fields, replace
from pathlib import Path
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from qtpy import QtCore, QtWidgets, QtGui
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from .sequence_plot import draw_sequence, sequence_view
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull
from scipy.ndimage import map_coordinates

from .geometry import Scanner, WaterSphere
from .importers import load_mesh, load_nifti, nifti_frames
from .pd_volume import PDVolume, discover_icbm_maps
from .parallel import acquisition_stats
from .protocol import Hardware, Protocol, timing, load_protocol, save_protocol
from .preview import acquire, validate_preview, resource_estimate, coverage_warning
from .bloch import estimate_work, ScanCancelled
from .presets import PRESET_NAMES, adapt_protocol, relaxation_defaults
from .session import write_session, read_session
from .pulseq_adapter import read_pulseq, compile_blocks, simulate_pulseq
from .exports import PRODUCTS, export_selected
from .field_model import shim_fit
from .prescan import adjust,measure,readiness
from .view_navigation import PLANES, move_crosshair, step_slice, is_drag
from .planning_geometry import (AXES,rotation,fov_corners,face_handles,planar_box,edit_geometry,world_points,oriented_bounds,slice_polygon)
from .localizer import scout_protocols,scout_hardware
from .scan_history import ScanHistory
from .compare_view import Comparison,HistoryList
from .pcfm_assist import AI_ENGINE,preview_protocol,preview_hardware


BG="#111923"
FG="#d7e4f0"
ACC="#55d5e9"
STYLE="""
QMainWindow,QWidget { background:#18232e; color:#d7e4f0; font-size:12px; }
QGroupBox { border:1px solid #465765; border-radius:4px; margin-top:12px; padding-top:7px; }
QGroupBox::title { subcontrol-origin:margin; left:8px; padding:0 3px; color:#90c9e6; }
QPushButton { background:#2e4253; border:1px solid #526b80; border-radius:4px; padding:6px; }
QPushButton:hover { background:#406079; }
QPushButton:disabled { color:#71808a; background:#24313c; }
QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox { background:#101923; border:1px solid #455a6b; padding:3px; }
QTabBar::tab { background:#263746; padding:7px 12px; border:1px solid #465765; }
QTabBar::tab:selected { background:#3a596e; color:white; }
QTabWidget::pane { border:1px solid #465765; }
QHeaderView::section { background:#304252; }
QProgressBar { border:1px solid #526b80; text-align:center; }
QProgressBar::chunk { background:#308caa; }
QSplitter::handle { background:#415464; }
QSplitter::handle:hover { background:#55a9bf; }
QPushButton:checked { background:#186f7e; border-color:#55d5e9; }
"""


def canvas():
    fig=Figure(figsize=(3,2),facecolor=BG,layout="constrained")
    return fig, FigureCanvasQTAgg(fig)


def style_axis(ax,title):
    ax.set_facecolor(BG); ax.set_title(title,color=FG,fontsize=9,loc="left")
    ax.tick_params(colors="#9fb4c5",labelsize=7)
    for spine in ax.spines.values(): spine.set_color("#536779")


class ResponsiveButton(QtWidgets.QPushButton):
    """Allow sidebar to shrink; keep full action name in tooltip/accessibility."""
    def __init__(self,label,parent=None):
        super().__init__(label,parent)
        self.full_label=label
        self.setToolTip(label);self.setAccessibleName(label)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,QtWidgets.QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(32)
    def minimumSizeHint(self):
        hint=super().minimumSizeHint()
        return QtCore.QSize(32,hint.height())
    def resizeEvent(self,event):
        super().resizeEvent(event)
        text=self.fontMetrics().elidedText(self.full_label,QtCore.Qt.TextElideMode.ElideRight,max(10,self.width()-20))
        if self.text()!=text:super().setText(text)


def sidebar_button(layout,label,fn):
    b=ResponsiveButton(label); b.clicked.connect(fn); layout.addWidget(b)
    return b


def button(layout,label,fn):
    b=QtWidgets.QPushButton(label);b.clicked.connect(fn);layout.addWidget(b)
    return b


def spin(lo,hi,value,step=1,decimals=2):
    w=QtWidgets.QDoubleSpinBox(); w.setDecimals(decimals); w.setRange(lo,hi)
    w.setSingleStep(step); w.setValue(value); w.setKeyboardTracking(False)
    return w


def integer(lo,hi,value):
    w=QtWidgets.QSpinBox(); w.setRange(lo,hi); w.setValue(value); w.setKeyboardTracking(False)
    return w


def scroll(widget):
    s=QtWidgets.QScrollArea(); s.setWidgetResizable(True); s.setWidget(widget)
    s.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    return s


def splitter(orientation):
    w=QtWidgets.QSplitter(orientation); w.setChildrenCollapsible(False); w.setHandleWidth(7)
    return w


def shell_mesh(inner,outer,length):
    """Annular open-bore cylinder, no end caps across bore."""
    theta=np.arange(128)*2*np.pi/128
    rings=[np.column_stack((r*np.cos(theta),r*np.sin(theta),np.full(128,z)))
           for r,z in [(inner,-length/2),(inner,length/2),(outer,-length/2),(outer,length/2)]]
    faces=[]
    for a,b in [(0,1),(3,2),(2,0),(1,3)]:
        for i in range(128):
            j=(i+1)%128
            faces.extend([4,a*128+i,a*128+j,b*128+j,b*128+i])
    return pv.PolyData(np.concatenate(rings),np.asarray(faces))


class ScanThread(QtCore.QThread):
    progress=QtCore.Signal(int)
    completed=QtCore.Signal(object)
    failed=QtCore.Signal(str)
    cancelled=QtCore.Signal()

    def __init__(self,p,h,s,parent=None):
        super().__init__(parent); self.p=p; self.h=h; self.s=s
        self._last_progress=-1

    def _progress(self,value):
        if self.isInterruptionRequested():raise ScanCancelled("Scan cancelled.")
        if value!=self._last_progress:
            self._last_progress=value; self.progress.emit(value)

    def run(self):
        try: self.completed.emit(acquire(self.p,self.h,self.s,self._progress))
        except ScanCancelled:self.cancelled.emit()
        except Exception as exc: self.failed.emit(str(exc))


class ScoutThread(ScanThread):
    def __init__(self,bounds,margin,h,s,parent=None):
        super().__init__(None,scout_hardware(h),s,parent)
        self.bounds=bounds;self.margin=margin
    def run(self):
        try:
            scouts={}
            for i,(axis,p) in enumerate(scout_protocols(self.bounds,self.margin,self.h)):
                result=acquire(p,self.h,self.s,lambda n:self._progress((i*100+n)//3))
                try:
                    im=np.array(result["magnitude"][0,:,:,0],copy=True)
                    u,v=AXES[axis]
                    a=result["affine_mm"]
                    # scout read/phase axes point along positive scanner u/v.
                    du,dv=p.voxel_mm[:2]; origin=a[:3,3]
                    extent=(origin[u]-du/2,origin[u]+(p.matrix[0]-.5)*du,
                            origin[v]-dv/2,origin[v]+(p.matrix[1]-.5)*dv)
                    scouts[axis]=(im,extent,p.center_mm[axis])
                finally:result.close()
            self.completed.emit(scouts)
        except ScanCancelled:self.cancelled.emit()
        except Exception as exc:self.failed.emit(str(exc))


class ExportThread(QtCore.QThread):
    completed=QtCore.Signal(str)
    failed=QtCore.Signal(str)
    def __init__(self,parent_folder,result,keys,parent=None):
        super().__init__(parent); self.parent_folder=parent_folder; self.result=result; self.keys=keys
    def run(self):
        folder=None
        try:
            folder=tempfile.mkdtemp(prefix="MRI_acquisition_",dir=self.parent_folder)
            export_selected(folder,self.result,self.keys)
            self.completed.emit(folder)
        except Exception as exc:
            self.failed.emit(f"{exc}" + (f"\nPartial export: {folder}" if folder else ""))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.scanner=Scanner(phantom=WaterSphere(inner_radius_m=.035)); self.imported=None; self.import_actor=None
        self.brain_actors=[]; self._calibration_identity=None
        self._last_field=3.; self.current_preset="ME-GRE"; self.phantom_source={"kind":"sphere","radius_mm":35.}; self.pulseq_state=None
        self.result=None; self.worker=None; self.export_worker=None; self._busy=True
        self.history=ScanHistory(limit=6);self.patient=None;self.patient_loaded=False
        self.localizer_ready=False;self._retain_saved_geometry=False;self.scouts={};self.planning_panes={};self.planning_overlays={}
        self._planning_drag=None;self._last_drag_render=0.;self._scan_started=0.;self._trusted_pcfm=None
        self.prescan_signature=None; self.prescan_iterations=0
        self.voxel=None; self.shared_peak=1.; self.result_axes={}; self._result_updating=False
        self.result_mode="overview"; self._result_press=None; self._result_layout=None; self._result_artists=[]; self.kspace_z=0
        self.setWindowTitle("MRI Digital Twin | Scanner Console 0.12")
        self.resize(1550,950); self.setStyleSheet(STYLE)
        root=QtWidgets.QWidget(); self.setCentralWidget(root)
        row=QtWidgets.QHBoxLayout(root); row.setContentsMargins(6,6,6,6)
        self.main_split=splitter(QtCore.Qt.Orientation.Horizontal); row.addWidget(self.main_split)
        self.sidebar=QtWidgets.QWidget(); side=QtWidgets.QVBoxLayout(self.sidebar);side.setContentsMargins(5,5,5,5);side.setSpacing(5)
        sidebar_scroll=scroll(self.sidebar); sidebar_scroll.setMinimumWidth(132);sidebar_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff);self.sidebar.setMinimumWidth(0); self.main_split.addWidget(sidebar_scroll)
        heading=QtWidgets.QLabel("<b>MRI Digital Twin</b><br>Scanner console · 0.12");heading.setWordWrap(True);heading.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,QtWidgets.QSizePolicy.Policy.Preferred);side.addWidget(heading)
        self.info=QtWidgets.QLabel(); self.info.setWordWrap(True); side.addWidget(self.info)
        group=QtWidgets.QGroupBox("Patient / phantom"); g=QtWidgets.QVBoxLayout(group)
        self.patient_button=sidebar_button(g,"1 · Patient details…",self._patient_dialog)
        self.patient_info=QtWidgets.QLabel("No patient registered");self.patient_info.setWordWrap(True);g.addWidget(self.patient_info)
        self.load_patient_button=sidebar_button(g,"2 · Place patient / load phantom…",self._import_phantom)
        self.demo_button=sidebar_button(g,"Place demo water/fat phantom",self._place_demo)
        self.model_info=QtWidgets.QLabel("Scanner empty"); self.model_info.setWordWrap(True)
        g.addWidget(self.model_info); side.addWidget(group)
        group=QtWidgets.QGroupBox("Protocol"); g=QtWidgets.QVBoxLayout(group)
        sidebar_button(g,"Load sequence…",self._load_protocol)
        sidebar_button(g,"Save sequence…",self._save_protocol)
        sidebar_button(g,"Pulseq workbench…",self._pulseq_workbench)
        side.addWidget(group)
        group=QtWidgets.QGroupBox("Configuration"); g=QtWidgets.QVBoxLayout(group)
        sidebar_button(g,"Load configuration…",self._load_session)
        sidebar_button(g,"Save configuration…",self._save_session)
        side.addWidget(group)
        group=QtWidgets.QGroupBox("3D display"); g=QtWidgets.QVBoxLayout(group)
        self.bore_check=QtWidgets.QCheckBox("Scanner bore"); self.bore_check.setChecked(True); g.addWidget(self.bore_check)
        self.coil_check=QtWidgets.QCheckBox("Receive array"); self.coil_check.setChecked(True); g.addWidget(self.coil_check)
        self.label_check=QtWidgets.QCheckBox("Channel labels"); g.addWidget(self.label_check)
        self.fov_check=QtWidgets.QCheckBox("FOV volume"); self.fov_check.setChecked(True); g.addWidget(self.fov_check)
        self.channel=QtWidgets.QComboBox(); self.channel.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,QtWidgets.QSizePolicy.Policy.Fixed);self.channel.addItems(["All channels"]+[f"Rx {i:02}" for i in range(1,17)])
        g.addWidget(self.channel)
        g.addWidget(QtWidgets.QLabel("Phantom opacity"))
        self.opacity=QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal); self.opacity.setRange(5,100); self.opacity.setValue(45)
        g.addWidget(self.opacity); sidebar_button(g,"Reset 3D camera",self._reset_camera)
        side.addWidget(group)
        group=QtWidgets.QGroupBox("Acquisition"); g=QtWidgets.QVBoxLayout(group)
        self.localizer_button=sidebar_button(g,"3 · Run localizer",self._localizer)
        self.scan_button=sidebar_button(g,"5 · SCAN  ▶",self._scan)
        self.scan_button.setStyleSheet("background:#186f7e;font-weight:bold;font-size:16px;padding:12px;")
        self.scan_time_sidebar=QtWidgets.QLabel("Estimated scanner time: —"); self.scan_time_sidebar.setWordWrap(True); g.addWidget(self.scan_time_sidebar)
        self.progress=QtWidgets.QProgressBar(); self.progress.setRange(0,100); g.addWidget(self.progress)
        self.export_button=sidebar_button(g,"Export data…",self._export); self.export_button.setEnabled(False)
        self.process_button=sidebar_button(g,"CLEAR-SWI / QSMxT…",self._process_gre);self.process_button.setEnabled(False)
        side.addWidget(group)
        self.side_status=QtWidgets.QLabel("Register a teaching case to begin."); self.side_status.setWordWrap(True); side.addWidget(self.side_status)
        for w in self.sidebar.findChildren(QtWidgets.QGroupBox):
            w.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,QtWidgets.QSizePolicy.Policy.Preferred)
            w.setMinimumWidth(0)
            if w.layout():w.layout().setContentsMargins(5,6,5,5)
        for w in self.sidebar.findChildren(QtWidgets.QLabel):
            w.setWordWrap(True);w.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,QtWidgets.QSizePolicy.Policy.Preferred)
        side.addStretch()
        history_group=QtWidgets.QGroupBox("Recent scans");history_layout=QtWidgets.QVBoxLayout(history_group)
        self.history_list=HistoryList();self.history_list.setWordWrap(True);history_layout.addWidget(self.history_list)
        history_hint=QtWidgets.QLabel("Drag into Compare A/B; double-click to review/export. Last six scans.")
        history_hint.setWordWrap(True);history_layout.addWidget(history_hint)
        self.history_list.itemDoubleClicked.connect(self._history_open)
        self.history_list.dragStarted.connect(self._open_compare)
        sidebar_button(history_layout,"Compare A/B",self._open_compare)
        sidebar_button(history_layout,"Remove selected scan",self._history_remove)
        side.addWidget(history_group)
        history_group.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,QtWidgets.QSizePolicy.Policy.Preferred)
        history_group.setMinimumWidth(0);history_hint.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,QtWidgets.QSizePolicy.Policy.Preferred)

        self.split=splitter(QtCore.Qt.Orientation.Vertical); self.main_split.addWidget(self.split)
        self.main_split.setStretchFactor(0,0); self.main_split.setStretchFactor(1,1); self.main_split.setSizes([244,1290])
        self.visual=QtWidgets.QTabWidget(); self.split.addWidget(self.visual)
        plan=QtWidgets.QWidget(); plan_layout=QtWidgets.QVBoxLayout(plan); plan_layout.setContentsMargins(3,3,3,3)
        plan_bar=QtWidgets.QHBoxLayout();plan_layout.addLayout(plan_bar)
        self.workflow_label=QtWidgets.QLabel("Register patient, then place phantom in scanner.");self.workflow_label.setWordWrap(True);plan_bar.addWidget(self.workflow_label,1)
        self.geometry_lock=QtWidgets.QComboBox();self.geometry_lock.addItems(["Lock matrix","Lock voxel size","Lock aspect ratio"]);plan_bar.addWidget(self.geometry_lock)
        self.follow_fov=QtWidgets.QCheckBox("Follow FOV centre");self.follow_fov.setChecked(True);plan_bar.addWidget(self.follow_fov)
        self.fit_button=button(plan_bar,"Fit FOV",self._fit_fov)
        self.reset_angle=button(plan_bar,"Reset angle",self._reset_orientation)
        self.plan_split=splitter(QtCore.Qt.Orientation.Vertical); plan_layout.addWidget(self.plan_split)
        self.plan_rows=[splitter(QtCore.Qt.Orientation.Horizontal) for _ in range(2)]
        for w in self.plan_rows:self.plan_split.addWidget(w); w.setMinimumHeight(100)
        view3d=QtWidgets.QWidget(); v3=QtWidgets.QVBoxLayout(view3d); v3.setContentsMargins(0,0,0,0)
        v3.addWidget(QtWidgets.QLabel("  3D scanner / phantom / receive array"))
        self.plotter=QtInteractor(view3d); v3.addWidget(self.plotter.interactor,1)
        view3d.setMinimumSize(100,90); self.plan_rows[0].addWidget(view3d)
        self.planning={}
        for title,axis,pos in [("Sagittal",0,(0,1)),("Axial",2,(1,0)),("Coronal / frontal",1,(1,1))]:
            pane=QtWidgets.QWidget(); lay=QtWidgets.QVBoxLayout(pane); lay.setContentsMargins(0,0,0,0)
            fig,cv=canvas(); lay.addWidget(cv,1)
            line=QtWidgets.QHBoxLayout(); line.addWidget(QtWidgets.QLabel("Slice position (mm)"))
            w=spin(-1000,1000,0,2,1); line.addWidget(w); lay.addLayout(line)
            self.planning[axis]=(title,fig,cv,w); self.planning_panes[axis]=pane;w.valueChanged.connect(self._refresh_views)
            cv.mpl_connect("button_press_event",lambda event,axis=axis:self._planning_click(event,axis))
            cv.mpl_connect("motion_notify_event",lambda event,axis=axis:self._planning_motion(event,axis))
            cv.mpl_connect("button_release_event",lambda event,axis=axis:self._planning_release(event,axis))
            cv.mpl_connect("scroll_event",lambda event,axis=axis:self._planning_scroll(event,axis))
            cv.mpl_connect("figure_leave_event",lambda event,axis=axis:self._planning_release(event,axis))
            pane.setMinimumSize(100,90); self.plan_rows[pos[0]].addWidget(pane)
        for w in self.plan_rows:
            w.setStretchFactor(0,1); w.setStretchFactor(1,1); w.setSizes([600,600])
        self.plan_split.setStretchFactor(0,1); self.plan_split.setStretchFactor(1,1); self.plan_split.setSizes([300,300])
        self.visual.addTab(plan,"Planning / Localizer")
        results=QtWidgets.QWidget(); rl=QtWidgets.QVBoxLayout(results)
        navigation=QtWidgets.QHBoxLayout(); rl.addLayout(navigation)
        self.result_buttons={}
        for mode,label in (("overview","Overview"),("magnitude","Magnitude / 3 planes"),("phase","Phase"),("kspace","Log k-space"),("map","Rx / map")):
            b=button(navigation,label,lambda checked=False,m=mode:self._set_result_mode(m)); b.setCheckable(True); self.result_buttons[mode]=b
        self.result_buttons["overview"].setChecked(True)
        navigation.addStretch()
        toolbar=QtWidgets.QHBoxLayout(); rl.addLayout(toolbar)
        toolbar.addWidget(QtWidgets.QLabel("Echo")); self.echo=QtWidgets.QComboBox(); toolbar.addWidget(self.echo)
        toolbar.addWidget(QtWidgets.QLabel("Plane"))
        self.result_plane=QtWidgets.QComboBox(); self.result_plane.addItems(["Axial","Sagittal","Coronal"]); toolbar.addWidget(self.result_plane)
        toolbar.addWidget(QtWidgets.QLabel("Slice")); self.result_slice=integer(0,0,0); toolbar.addWidget(self.result_slice)
        toolbar.addWidget(QtWidgets.QLabel("Rx channel")); self.result_coil=integer(1,16,1); toolbar.addWidget(self.result_coil)
        toolbar.addStretch()
        windowline=QtWidgets.QHBoxLayout(); rl.addLayout(windowline)
        windowline.addWidget(QtWidgets.QLabel("Magnitude window (% of shared echo peak)"))
        self.mag_window=integer(1,300,100); windowline.addWidget(self.mag_window)
        windowline.addWidget(QtWidgets.QLabel("Map"))
        self.result_map=QtWidgets.QComboBox(); self.result_map.addItems(["Rx magnitude","Rx phase","B0 before shim","B0 after shim","B1+ scale","Tissue labels","Mixed tissue fraction","Acquired k-space mask"])
        windowline.addWidget(self.result_map)
        windowline.addStretch()
        self.kspace_view=QtWidgets.QComboBox(); self.kspace_view.addItems(["Acquired k-space","GRAPPA-filled k-space"]); windowline.addWidget(self.kspace_view)
        self.result_hint=QtWidgets.QLabel("Click a panel to enlarge. Drag crosshair to navigate; wheel changes slice."); self.result_hint.setWordWrap(True); rl.addWidget(self.result_hint)
        self.result_fig,self.result_canvas=canvas(); rl.addWidget(self.result_canvas,1)
        self.visual.addTab(results,"Acquired images / k-space")
        self.comparison=Comparison(self.history);self.compare_tab=self.visual.addTab(self.comparison,"Compare A/B")
        for w in (self.echo,self.result_coil,self.mag_window,self.result_map,self.kspace_view):
            (w.currentIndexChanged if isinstance(w,QtWidgets.QComboBox) else w.valueChanged).connect(self._draw_result)
        self.result_slice.valueChanged.connect(self._slice_changed)
        self.result_plane.currentIndexChanged.connect(self._plane_changed)
        self.result_canvas.mpl_connect("button_press_event",self._result_click)
        self.result_canvas.mpl_connect("motion_notify_event",self._result_motion)
        self.result_canvas.mpl_connect("button_release_event",self._result_release)
        self.result_canvas.mpl_connect("scroll_event",self._result_scroll)
        self.result_canvas.mpl_connect("figure_leave_event",lambda event:setattr(self,"_result_press",None))
        self._draw_result()

        lower=QtWidgets.QWidget(); ll=QtWidgets.QVBoxLayout(lower); ll.setContentsMargins(0,0,0,0)
        self.settings=QtWidgets.QTabWidget(); ll.addWidget(self.settings,1)
        self.hwidgets={}; self.pwidgets={}
        hw=self._form_tab("General / System")
        self._add(hw,self.hwidgets,"b0_t","B0 (T)",spin(.05,20,3,.1,3))
        self.auto_field=QtWidgets.QCheckBox("Adapt contrast defaults on B0 change"); self.auto_field.setChecked(True); hw.addRow(self.auto_field)
        self.field_note=QtWidgets.QLabel("Reference protocol settings; hardware limits retained."); self.field_note.setWordWrap(True); hw.addRow(self.field_note)
        button_row=QtWidgets.QHBoxLayout(); button(button_row,"1.5 T",lambda:self.hwidgets["b0_t"].setValue(1.5)); button(button_row,"3 T",lambda:self.hwidgets["b0_t"].setValue(3)); button(button_row,"7 T",lambda:self.hwidgets["b0_t"].setValue(7)); hw.addRow(button_row)
        nucleus=QtWidgets.QComboBox(); nucleus.addItems(["1H","2H"])
        self._add(hw,self.hwidgets,"nucleus","Nucleus (1H MRI / 2H tracer)",nucleus)
        self._add(hw,self.hwidgets,"d2_relative_concentration","2H relative aqueous concentration",spin(0,100,1,.05,4))
        hw.addRow("2H model",QtWidgets.QLabel("Relative aqueous tracer signal; no metabolite spectrum"))
        self.freq=QtWidgets.QLabel(); hw.addRow("Larmor / RF carrier",self.freq)
        self._add(hw,self.hwidgets,"carrier_offset_hz","RF centre offset (Hz)",spin(-100000,100000,0,10,1))
        self._add(hw,self.hwidgets,"uniform_b0_offset_hz","Uniform B0 offset (Hz)",spin(-100000,100000,0,10,1))
        self._add(hw,self.hwidgets,"gradient_max_mt_m","Max gradient per axis (mT/m)",spin(1,300,80,5))
        self._add(hw,self.hwidgets,"slew_max_t_m_s","Max slew per axis (T/m/s)",spin(1,1000,200,10))
        self._add(hw,self.hwidgets,"rf_max_ut","Peak RF B1 limit (µT)",spin(.1,1000,20,1))
        hw.addRow("Hardware",QtWidgets.QLabel("Ideal Tx · 16 Rx loops · fixed bore"))
        material=QtWidgets.QComboBox();material.addItems(["Field-dependent","Fixed 3T"])
        self._add(hw,self.hwidgets,"tissue_defaults","Built-in tissue relaxation presets",material)
        material_btn=QtWidgets.QPushButton("Edit imported PD relaxation…"); material_btn.clicked.connect(self._edit_pd_relaxation); hw.addRow(material_btn)
        map_btn=QtWidgets.QPushButton("Attach quantitative relaxation maps…"); map_btn.clicked.connect(self._attach_relaxation_maps); hw.addRow(map_btn)

        seq=QtWidgets.QWidget(); sl=QtWidgets.QHBoxLayout(seq); sl.setContentsMargins(3,3,3,3)
        self.sequence_split=splitter(QtCore.Qt.Orientation.Horizontal); sl.addWidget(self.sequence_split)
        sw=QtWidgets.QWidget(); sf=QtWidgets.QFormLayout(sw)
        self.sequence_split.addWidget(scroll(sw))
        self.preset_select=QtWidgets.QComboBox(); self.preset_select.addItems(list(PRESET_NAMES)); sf.addRow("Protocol library",self.preset_select)
        preset_row=QtWidgets.QHBoxLayout(); button(preset_row,"Apply preset",self._apply_selected_preset); sf.addRow(preset_row)
        self._add(sf,self.pwidgets,"name","Protocol name",QtWidgets.QLineEdit())
        family=QtWidgets.QComboBox(); family.addItems(["GRE","Spin Echo","EPI","MP2RAGE"])
        self._add(sf,self.pwidgets,"family","Acquisition family",family)
        self._add(sf,self.pwidgets,"te_ms","Echo times (ms, comma-separated)",QtWidgets.QLineEdit())
        self._add(sf,self.pwidgets,"rf_ms","RF duration (ms)",spin(.02,20,1,.1,3))
        polarity=QtWidgets.QComboBox(); polarity.addItems(["Bipolar","Monopolar"])
        self._add(sf,self.pwidgets,"readout","Readout train",polarity)
        self._add(sf,self.pwidgets,"spoiler_cycles","Spoiler (cycles / readout voxel)",spin(0,20,2,.5))
        shape=QtWidgets.QComboBox(); shape.addItems(["Auto","Rectangular","Hamming sinc","Hann sinc","Gaussian"])
        self._add(sf,self.pwidgets,"rf_shape","RF envelope",shape)
        self._add(sf,self.pwidgets,"rf_tbw","Nominal RF time-bandwidth",spin(1,12,4,.5,2))
        spoiling=QtWidgets.QComboBox(); spoiling.addItems(["RF + gradient","Gradient only","Ideal transverse reset"])
        self._add(sf,self.pwidgets,"spoiling","Spoiling (Bloch)",spoiling)
        self._add(sf,self.pwidgets,"rf_spoiling_deg","RF phase increment (°)",spin(-360,360,117,1,2))
        self._add(sf,self.pwidgets,"dummy_scans","Dummy excitations (Bloch)",integer(0,2000,32))
        order=QtWidgets.QComboBox(); order.addItems(["Linear","Centric"])
        self._add(sf,self.pwidgets,"phase_order","Phase encoding order (Bloch)",order)
        self._add(sf,self.pwidgets,"refocus_deg","Refocusing flip (°; SE)",spin(.1,180,180,5,2))
        self._add(sf,self.pwidgets,"refocus_ms","Refocusing duration (ms; SE)",spin(.02,20,4,.1,3))
        self._add(sf,self.pwidgets,"refocus_phase_deg","Refocusing relative phase (°; SE)",spin(-360,360,90,5,2))
        self._add(sf,self.pwidgets,"epi_spacing_ms","EPI echo spacing (ms)",spin(.05,100,1.5,.1,3))
        self._add(sf,self.pwidgets,"mp_cycle_ms","MP2RAGE inversion cycle TR (ms)",spin(100,30000,5000,100,2))
        self._add(sf,self.pwidgets,"mp_ti1_ms","MP2RAGE TI1 (ms)",spin(1,30000,700,50,2))
        self._add(sf,self.pwidgets,"mp_ti2_ms","MP2RAGE TI2 (ms)",spin(1,30000,2500,50,2))
        self._add(sf,self.pwidgets,"mp_flip2_deg","MP2RAGE INV2 flip (°)",spin(.1,90,5,1,2))
        self._add(sf,self.pwidgets,"mp_inversion_efficiency","MP2RAGE inversion efficiency",spin(.01,1,.96,.01,3))
        self._add(sf,self.pwidgets,"mp_inversion_ms","MP2RAGE inversion duration (ms)",spin(.1,100,10,1,2))
        seq_right=QtWidgets.QWidget(); seq_layout=QtWidgets.QVBoxLayout(seq_right);seq_layout.setContentsMargins(2,2,2,2);seq_layout.setSpacing(3)
        controls=QtWidgets.QHBoxLayout();seq_layout.addLayout(controls)
        self.seq_view=QtWidgets.QComboBox();self.seq_view.addItems(["Active events","Full TR","MP2RAGE cycle","INV2 kernel"]);self.seq_view.setToolTip("Active events excludes idle recovery time. Full TR preserves the full time axis. MP2RAGE cycle shows the complete inversion cycle.")
        self.seq_line=QtWidgets.QComboBox();self.seq_line.addItems(["Outer +ky/+kz","Central ky/kz","Outer −ky/−kz"]);self.seq_line.setToolTip("Representative encoded line, not all phase encodes superimposed.")
        controls.addWidget(self.seq_view);controls.addWidget(self.seq_line);controls.addStretch()
        button(controls,"Expand",self._expand_sequence)
        self.sequence_pages=QtWidgets.QTabWidget();seq_layout.addWidget(self.sequence_pages,1)
        waveform=QtWidgets.QWidget();wave_layout=QtWidgets.QVBoxLayout(waveform);wave_layout.setContentsMargins(0,0,0,0);wave_layout.setSpacing(0)
        self.seq_fig,self.seq_canvas=canvas();self.seq_canvas.setMinimumHeight(120)
        self.seq_toolbar=NavigationToolbar2QT(self.seq_canvas,waveform,coordinates=False);self.seq_toolbar.setIconSize(QtCore.QSize(15,15))
        wave_layout.addWidget(self.seq_toolbar);wave_layout.addWidget(self.seq_canvas,1)
        self.sequence_pages.addTab(waveform,"Waveforms")
        self.event_table=QtWidgets.QTableWidget(0,5); self.event_table.setHorizontalHeaderLabels(["Event","Start (ms)","End (ms)","Amplitude / samples","Detail"]); self.event_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.event_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.sequence_pages.addTab(self.event_table,"Event table")
        self.sequence_split.addWidget(seq_right);self.sequence_split.setSizes([350,850])
        self.seq_view.currentIndexChanged.connect(self._redraw_sequence_only);self.seq_line.currentIndexChanged.connect(self._redraw_sequence_only)
        self.settings.addTab(seq,"Sequence Editor")

        routine=self._form_tab("Routine / Contrast")
        self._add(routine,self.pwidgets,"tr_ms","TR (ms)",spin(.1,10000,24,1,3))
        self._add(routine,self.pwidgets,"flip_deg","Flip angle (°)",spin(.1,180,15,1))
        self._add(routine,self.pwidgets,"bandwidth_hz_px","Receiver bandwidth (Hz/pixel)",spin(10,10000,500,50))
        self._add(routine,self.pwidgets,"averages","Averages",integer(1,64,1))
        self.acquisition_mode=QtWidgets.QLabel(); routine.addRow("Acquisition",self.acquisition_mode)
        parallel=QtWidgets.QComboBox(); parallel.addItems(["Off","GRAPPA","CAIPIRINHA"])
        self._add(routine,self.pwidgets,"parallel_mode","Parallel imaging",parallel)
        self._add(routine,self.pwidgets,"accel_y","Acceleration Ry (phase)",integer(1,8,2))
        self._add(routine,self.pwidgets,"accel_z","Acceleration Rz (partition)",integer(1,4,1))
        self._add(routine,self.pwidgets,"caipi_shift","CAIPI shift (ky lines)",integer(0,7,1))
        self._add(routine,self.pwidgets,"acs_y","ACS phase lines",integer(1,512,24))
        self._add(routine,self.pwidgets,"acs_z","ACS partitions",integer(1,512,16))
        self._add(routine,self.pwidgets,"grappa_lambda","GRAPPA regularization",spin(.000001,1,.001,.001,6))
        self.parallel_info=QtWidgets.QLabel();self.parallel_info.setWordWrap(True);routine.addRow("Sampling",self.parallel_info)
        self.contrast_note=QtWidgets.QLabel(); self.contrast_note.setWordWrap(True); routine.addRow("Sequence description",self.contrast_note)
        self.scan_time=QtWidgets.QLabel(); routine.addRow("Nominal scan time",self.scan_time)

        res=self._form_tab("Resolution / Geometry")
        for name,label,defaults,limits in [("fov_mm","FOV (x/y/z, mm)",(256,256,256),(.1,1000)),
            ("matrix","Matrix (x/y/z)",(64,64,64),(1,512)),
            ("center_mm","FOV centre (scanner x/y/z, mm)",(0,0,0),(-1000,1000)),
            ("orientation_deg","Angulation (extrinsic X/Y/Z, °)",(0,0,0),(-180,180))]:
            w=QtWidgets.QWidget(); horizontal=QtWidgets.QHBoxLayout(w); horizontal.setContentsMargins(0,0,0,0)
            ws=[]
            for i,x in enumerate(defaults):
                lo,hi=limits
                if name=="matrix" and i<2:lo=4
                a=integer(lo,hi,x) if name=="matrix" else spin(lo,hi,x,1 if i==2 else 5,2)
                horizontal.addWidget(a); a.valueChanged.connect(self._settings_changed); ws.append(a)
            self.pwidgets[name]=ws; res.addRow(label,w)
        self.resolution=QtWidgets.QLabel(); res.addRow("Voxel size (mm)",self.resolution)
        self.resources=QtWidgets.QLabel(); self.resources.setWordWrap(True); res.addRow("Estimated resources",self.resources)
        self.margin=spin(0,100,20,5,1); res.addRow("Localizer margin per side (mm)",self.margin)
        res.addRow("Orientation",QtWidgets.QLabel("Logical read/phase/slice axes; Nz=1 selects an oriented 2D slice"))
        self.slice_info=QtWidgets.QLabel(); self.slice_info.setWordWrap(True); res.addRow("Slice / slab",self.slice_info)

        adjustments=self._form_tab("Adjustments / Shim")
        for key,label in [("b0_x_ppm","B0 linear X"),("b0_y_ppm","B0 linear Y"),("b0_z_ppm","B0 linear Z"),
                          ("b0_z2_ppm","B0 Z² − (X²+Y²)/2"),("b0_xy_ppm","B0 XY"),("b0_local_ppm","Local Gaussian B0 perturbation")]:
            self._add(adjustments,self.hwidgets,key,label+" (ppm)",spin(-20,20,0,.1,3))
        mode=QtWidgets.QComboBox(); mode.addItems(["Off","First order","Second order"])
        self._add(adjustments,self.hwidgets,"shim_mode","Automatic shim fit",mode)
        for key,label in [("shim_zero_ppm","Manual shim Z0"),("shim_x_ppm","Manual shim X"),("shim_y_ppm","Manual shim Y"),
                          ("shim_z_ppm","Manual shim Z"),("shim_z2_ppm","Manual shim Z2"),("shim_xy_ppm","Manual shim XY")]:
            self._add(adjustments,self.hwidgets,key,label+" (ppm)",spin(-20,20,0,.1,3))
        self.shim_info=QtWidgets.QLabel(); self.shim_info.setWordWrap(True); adjustments.addRow("Prescan field statistics",self.shim_info)
        self.prescan_status=QtWidgets.QLabel("Prescan not performed");self.prescan_status.setWordWrap(True);adjustments.addRow(self.prescan_status)
        self.prescan_order=QtWidgets.QComboBox();self.prescan_order.addItems(["First order","Second order"]);self.prescan_order.setCurrentIndex(1);adjustments.addRow("Prescan shim order",self.prescan_order)
        self.prescan_gain=spin(.05,1,.65,.05,2);adjustments.addRow("Adjustment gain",self.prescan_gain)
        self.prescan_std=spin(.1,1000,10,1,2);adjustments.addRow("Target B0 std (Hz)",self.prescan_std)
        self.prescan_freq=spin(.1,100,2,.5,2);adjustments.addRow("Target frequency error (Hz)",self.prescan_freq)
        self.prescan_tx=spin(.001,1,.03,.01,3);adjustments.addRow("Target relative B1+ mean error",self.prescan_tx)
        for name,fn in (("Load mild field imperfections",self._prescan_example),("Measure field",self._prescan_measure),("Run adjustment iteration",self._prescan_step),("Reset shim / frequency",self._prescan_reset)):
            b=QtWidgets.QPushButton(name);b.clicked.connect(fn);adjustments.addRow(b)
        self._add(adjustments,self.hwidgets,"b1_scale","Mean B1+ / nominal",spin(.05,3,1,.05,3))
        self._add(adjustments,self.hwidgets,"b1_x_pct","B1+ X gradient (% at 80 mm)",spin(-100,100,0,5,1))
        adjustments.addRow(QtWidgets.QLabel("Ideal harmonic shim channels; no actual coil-current limits. Fields referenced to scanner isocentre."))

        artifacts=self._form_tab("Artifacts / Recon")
        self._add(artifacts,self.hwidgets,"ghost_deg","Alternating ky phase difference (°)",spin(-180,180,0,5,2))
        self._add(artifacts,self.hwidgets,"noise_std","Receiver noise std (a.u., image-equivalent)",spin(0,1,0,.001,5))
        self._add(artifacts,self.hwidgets,"seed","Noise random seed",integer(0,2147483647,42))
        self._add(artifacts,self.hwidgets,"kspace_fraction_pct","Central k-space support (%)",spin(1,100,100,5,1))
        filter_box=QtWidgets.QComboBox(); filter_box.addItems(["None","Hann"])
        self._add(artifacts,self.hwidgets,"apodization","Reconstruction filter",filter_box)
        artifacts.addRow(QtWidgets.QLabel("Truncation is retrospective zero-fill; nominal scan time unchanged. Ghost phase is a controlled line error."))

        compute=self._form_tab("Simulation / Compute")
        engine=QtWidgets.QComboBox(); engine.addItems(["Bloch","Analytical",AI_ENGINE])
        self._add(compute,self.hwidgets,"simulation_engine","Acquisition engine",engine)
        self._add(compute,self.hwidgets,"ai_preview_matrix","AI preview max matrix axis (0=full)",integer(0,512,96))
        self._add(compute,self.hwidgets,"ai_preview_supersampling","AI preview subvoxel samples (0=unchanged)",integer(0,4,1))
        for key,label in (("pcfm_code_path","PCFM local model.py"),("pcfm_checkpoint","PCFM local model.safetensors")):
            field=QtWidgets.QLineEdit();row=QtWidgets.QHBoxLayout();row.addWidget(field)
            pick=QtWidgets.QPushButton("Browse…");row.addWidget(pick)
            pick.clicked.connect(lambda checked=False,w=field,k=key:self._pick_pcfm(w,k))
            self.hwidgets[key]=field;field.editingFinished.connect(self._settings_changed);compute.addRow(label,row)
        self.ai_note=QtWidgets.QLabel("Experimental AI preview: reduced matrix + Bloch; PCFM only when explicitly configured and passing complex-signal checks. No validated model acceleration yet.")
        self.ai_note.setWordWrap(True);compute.addRow(self.ai_note)
        encoding=QtWidgets.QComboBox();encoding.addItems(["Steady-state FFT","Direct"])
        self._add(compute,self.hwidgets,"bloch_encoding","Bloch encoding",encoding)
        self._add(compute,self.hwidgets,"bloch_readout_nodes","Max readout interpolation nodes",integer(2,65,17))
        self._add(compute,self.hwidgets,"supersampling","Subvoxel samples per axis",integer(1,4,2))
        self._add(compute,self.hwidgets,"field_bins","B0 interpolation bins (analytical only)",integer(2,32,8))
        gpu=QtWidgets.QComboBox(); gpu.addItems(["Auto","CPU","CUDA"])
        self._add(compute,self.hwidgets,"fft_backend","Compute device",gpu)
        self._add(compute,self.hwidgets,"bloch_rf_step_us","Maximum RF integration step (µs)",spin(.1,100,10,1,2))
        self._add(compute,self.hwidgets,"bloch_slice_extent","2D excitation support (× thickness; 0=full object)",integer(0,15,3))
        decay=QtWidgets.QComboBox(); decay.addItems(["Effective T2*","Intrinsic T2","Isochromats (T2*)"])
        self._add(compute,self.hwidgets,"bloch_decay","Transverse relaxation model",decay)
        self._add(compute,self.hwidgets,"bloch_isochromats","Isochromats per spatial sample",integer(3,64,5))
        support=QtWidgets.QComboBox(); support.addItems(["Prescribed FOV","Full phantom"])
        self._add(compute,self.hwidgets,"bloch_support","Encoded spin support (Bloch)",support)
        self._add(compute,self.hwidgets,"bloch_chunk_spins","Spin batch size",integer(256,65536,16384))
        self.work_info=QtWidgets.QLabel(); self.work_info.setWordWrap(True); compute.addRow("Bloch workload",self.work_info)
        hint=QtWidgets.QLabel("Steady-state FFT: finite RF Bloch with ideal transverse reset; no preparation transients or imperfect spoiling. GRE/SE/MP2RAGE; EPI uses direct ADC. Direct retains actual TR history. CUDA optional."); hint.setWordWrap(True); compute.addRow(hint)

        sar=self._form_tab("RF / SAR")
        self._add(sar,self.hwidgets,"absorption_w_per_ut2","Absorbed RF calibration (W/µT²)",spin(0,100000,0,.1,5))
        self._add(sar,self.hwidgets,"absorbing_mass_kg","Absorbing mass (kg)",spin(.001,300,2.14466,.1,5))
        self.sar_info=QtWidgets.QLabel(); self.sar_info.setWordWrap(True); sar.addRow("RF / SAR calculation",self.sar_info)
        warning=QtWidgets.QLabel("Enter an independently determined sample-absorbed power coefficient for the current B0, coil and load. Zero = uncalibrated. No local 10 g SAR or clinical safety assessment.")
        warning.setWordWrap(True); sar.addRow(warning)
        self.validation=QtWidgets.QLabel(); self.validation.setWordWrap(True); ll.addWidget(self.validation)
        self.split.addWidget(lower); self.split.setStretchFactor(0,2); self.split.setStretchFactor(1,1)
        self.split.setSizes([620,310])

        self._build_scene()
        self.sphere.SetVisibility(False);self.fat_actor.SetVisibility(False)
        self.bore_check.toggled.connect(self._visibility); self.coil_check.toggled.connect(self._visibility)
        self.label_check.toggled.connect(self._visibility); self.fov_check.toggled.connect(self._visibility)
        self.channel.currentIndexChanged.connect(self._visibility); self.opacity.valueChanged.connect(self._visibility)
        self._busy=False
        self._apply_protocol(Protocol())
        self._workflow_update();self._reset_camera()
        self.cancel_scan_button=QtWidgets.QPushButton("Cancel scan"); self.cancel_scan_button.clicked.connect(self._cancel_scan)
        self.statusBar().addPermanentWidget(self.cancel_scan_button); self.cancel_scan_button.hide()
        self.statusBar().showMessage("Register a patient or teaching ID to start.")

    def _form_tab(self,title):
        w=QtWidgets.QWidget(); f=QtWidgets.QFormLayout(w); f.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.settings.addTab(scroll(w),title); return f

    def _add(self,form,store,name,label,w):
        store[name]=w; form.addRow(label,w)
        if isinstance(w,QtWidgets.QLineEdit): w.editingFinished.connect(self._settings_changed)
        elif isinstance(w,QtWidgets.QComboBox): w.currentIndexChanged.connect(self._settings_changed)
        else: w.valueChanged.connect(self._settings_changed)

    def _hardware(self): return Hardware(**{k:(w.currentText() if isinstance(w,QtWidgets.QComboBox) else w.text() if isinstance(w,QtWidgets.QLineEdit) else w.value()) for k,w in self.hwidgets.items()})

    def _protocol(self):
        d={}
        for k,w in self.pwidgets.items():
            if isinstance(w,list): d[k]=tuple(a.value() for a in w)
            elif k=="te_ms": d[k]=tuple(float(x.strip()) for x in w.text().split(","))
            elif isinstance(w,QtWidgets.QLineEdit): d[k]=w.text()
            elif isinstance(w,QtWidgets.QComboBox): d[k]=w.currentText()
            else: d[k]=w.value()
        return Protocol(**d)

    def _apply_protocol(self,p):
        # Reject settings outside the editor's range instead of silently clipping.
        for f in fields(p):
            k=f.name; w=self.pwidgets[k]; v=getattr(p,k)
            for a,x in zip(w,v) if isinstance(w,list) else [(w,v)]:
                if isinstance(a,(QtWidgets.QSpinBox,QtWidgets.QDoubleSpinBox)) and not a.minimum()<=x<=a.maximum():
                    raise ValueError(f"{k} is outside console range.")
        self._busy=True
        try:
            for f in fields(p):
                k=f.name; w=self.pwidgets[k]; v=getattr(p,k)
                if isinstance(w,list):
                    for a,x in zip(w,v): a.setValue(x)
                elif k=="te_ms": w.setText(", ".join(f"{x:g}" for x in v))
                elif isinstance(w,QtWidgets.QLineEdit): w.setText(v)
                elif isinstance(w,QtWidgets.QComboBox): w.setCurrentText(v)
                else: w.setValue(v)
        finally: self._busy=False
        self._settings_changed()

    def _apply_selected_preset(self):
        try:
            name=self.preset_select.currentText(); h=self._hardware()
            q=adapt_protocol(self._protocol(),h,name,keep_geometry=self.localizer_ready)
            self.current_preset=name
            if q.family!="GRE":
                self._require_bloch()
                if q.family=="MP2RAGE":self.hwidgets["bloch_encoding"].setCurrentText("Steady-state FFT")
                if q.family=="Spin Echo":self.hwidgets["bloch_decay"].setCurrentText("Intrinsic T2")
                else:self.hwidgets["bloch_decay"].setCurrentText("Effective T2*")
            elif q.family=="GRE":self.hwidgets["bloch_decay"].setCurrentText("Effective T2*")
            self._apply_protocol(q)
            self.side_status.setText(f"Loaded {name} example at {h.b0_t:g} T. Geometry and timing editable.")
        except Exception as exc:self._error("Preset",exc)

    def _field_adapt(self,p,h):
        # Only react to a B0 edit, never to session load or ordinary parameter edits.
        self._last_field=h.b0_t
        if not self.auto_field.isChecked():return p,h
        name=self.current_preset
        if p.family=="Spin Echo" and "Spin Echo" not in name:name="Spin Echo"
        elif p.family=="EPI":name="EPI"
        elif p.family=="MP2RAGE":name="MP2RAGE"
        elif p.family=="GRE" and ("Spin Echo" in name or name in ("EPI","MP2RAGE")):name="ME-GRE"
        self.current_preset=name
        q=adapt_protocol(p,h,name,keep_geometry=True)
        self._busy=True
        try:
            # RF frequency and calibration depend on field. Keep user-defined
            # gradient hardware, geometry, phantom and numerical settings.
            for k in ("carrier_offset_hz","uniform_b0_offset_hz","absorption_w_per_ut2",
                      "shim_zero_ppm","shim_x_ppm","shim_y_ppm","shim_z_ppm","shim_z2_ppm","shim_xy_ppm"):
                self.hwidgets[k].setValue(0)
            if self.scanner.phantom.kind=="pd_volume" and not self.scanner.phantom.heterogeneous and not self.scanner.phantom.quantitative:
                t1,t2,t2s=relaxation_defaults(h.b0_t)
                self.scanner=replace(self.scanner,phantom=replace(self.scanner.phantom,t1_s=t1,t2_s=t2,t2star_s=t2s))
                self.model_info.setText(f"{self.imported.name}\nRelative PD proxy · T1 {t1*1000:g}, T2 {t2*1000:g}, T2* {t2s*1000:g} ms")
            self.preset_select.setCurrentText(name)
            self.field_note.setText(f"Applied {name} field defaults; geometry and hardware limits retained. RF offsets/manual shim/SAR calibration reset.")
        finally:self._busy=False
        self._apply_protocol(q)
        return self._protocol(),self._hardware()

    def _settings_changed(self,*args):
        if self._busy:return
        try:
            p,h=self._protocol(),self._hardware()
            if h.b0_t!=self._last_field:
                p,h=self._field_adapt(p,h)
            ident=(h.b0_t,h.nucleus,self.scanner.phantom.kind,self.scanner.phantom.inner_radius_m,self.imported.name if self.imported else None)
            if self._calibration_identity is not None and ident!=self._calibration_identity and h.absorption_w_per_ut2:
                w=self.hwidgets["absorption_w_per_ut2"]
                blocked=w.blockSignals(True); w.setValue(0); w.blockSignals(blocked)
                h=self._hardware()
            self._calibration_identity=ident
            t=timing(p,h)
            stats=acquisition_stats(p); seconds=stats["nominal_scan_time_s"]; rounded=int(np.ceil(seconds))
            estimate=f"{rounded//60:02d}:{rounded%60:02d} ({seconds:.2f} s)"
            self.scan_time_sidebar.setText("Estimated scanner time: "+estimate if not t["errors"] else "Estimated scanner time: invalid timing")
            self.parallel_info.setText(f"{stats['acquired_lines']:,}/{stats['total_lines']:,} lines · ACS {stats['acs_lines']:,} · effective R {stats['effective_acceleration']:.2f}")
            mode="2D" if p.is_2d else "3D"
            self.info.setText(f"{h.b0_t:g} T · {h.nucleus} · 16 Rx\n{p.name} · {mode} {p.family}\n{h.simulation_engine} · {len(p.te_ms)} image echo(es)")
            self.contrast_note.setText("MP2RAGE: two partition-encoded GRE trains per inversion; UNI from complex INV1/INV2." if p.family=="MP2RAGE" else "Single-shot GRE-EPI; TE at central ky; line times vary; phase-order setting ignored." if p.family=="EPI" else "Finite excitation/refocusing; use intrinsic T2 or sampled isochromats." if p.family=="Spin Echo" else "Gradient echo; SWI/QSM presets acquire complex source images, not final SWI/QSM maps.")
            self.acquisition_mode.setText("2D single-shot EPI · bipolar readouts" if p.family=="EPI" else ("2D Cartesian · read · phase · selective oriented slab" if p.is_2d else "3D Cartesian · x read · y phase · z partition"))
            profile="finite RF Bloch profile" if h.simulation_engine in ("Bloch",AI_ENGINE) else "ideal top-hat excitation"
            self.slice_info.setText(f"Nominal {p.fov_mm[2]:g} mm slice · Gslice {t['slice_gradient_mt_m']:.2f} mT/m · {profile}" if p.is_2d else f"{p.fov_mm[2]:g} mm volume · {p.matrix[2]} partitions · nonselective RF")
            if self.imported is None or self.scanner.phantom.kind=="pd_volume":
                try:
                    _,stats=shim_fit(p,h,self.scanner.phantom)
                    self.shim_info.setText(f"B0 std: {stats['pre_std_hz']:.3f} → {stats['post_std_hz']:.3f} Hz | RMS: {stats['pre_rms_hz']:.3f} → {stats['post_rms_hz']:.3f} Hz | ROI {stats['roi_samples']} samples")
                except ValueError as exc:self.shim_info.setText(str(exc))
            else:self.shim_info.setText("Quantitative phantom required.")
            if self.prescan_signature is not None and self.prescan_signature!=self._prescan_key(p,h):
                self.prescan_status.setText("Prescan stale — geometry or field changed.");self.prescan_status.setStyleSheet("color:#ffc57a")
            self.freq.setText(f"{h.larmor_hz/1e6:.6f} / {t['rf_carrier_hz']/1e6:.6f} MHz")
            if h.simulation_engine in ("Bloch",AI_ENGINE):
                work=estimate_work(p,h,self.scanner)
                self.scan_time.setText(estimate+(" · inversion cycles; excludes prescan" if p.family=="MP2RAGE" else " · includes dummy TRs; excludes prescan"))
                self.work_info.setText((f"MP2RAGE · ≤ {work['spin_upper']:,} spins · bounded partition interpolation + 3D FFT; ideal inversion and spoiling." if p.family=="MP2RAGE" else f"Steady-state FFT · ≤ {work['spin_upper']:,} spins · {h.bloch_readout_nodes} max temporal nodes per echo; ideal transverse reset, no dummy-scan transients." if h.bloch_encoding=="Steady-state FFT" and p.family in ("GRE","Spin Echo","MP2RAGE") else f"Direct ADC · ≤ {work['spin_upper']:,} spins · {work['tr_count']:,} TRs · {work['adc_count']:,} ADC samples · ≤ {work['spin_adc_upper']:.3g} spin/sample contributions. Runtime depends on hardware."))
            else:
                self.scan_time.setText(estimate+" · nominal scanner time; analytical model assumes steady state")
                self.work_info.setText("Analytical preview: finite RF shape, dummy scans, explicit spoiling and phase order are not simulated.")
            self.resolution.setText(" × ".join(f"{x:.3f}" for x in p.voxel_mm))
            effective=preview_protocol(p,h.ai_preview_matrix) if h.simulation_engine==AI_ENGINE else p
            disk,ram=resource_estimate(effective,self.scanner,preview_hardware(h) if h.simulation_engine==AI_ENGINE else h)
            if h.simulation_engine==AI_ENGINE:
                self.ai_note.setText(f"Experimental preview matrix {effective.matrix}; requested {p.matrix}. Subvoxels ×{preview_hardware(h).supersampling} per axis. "
                    +("PCFM files configured; candidate forecasts must pass physical checks." if h.pcfm_code_path and h.pcfm_checkpoint else "No PCFM files selected; exact Bloch preview fallback."))
            self.resources.setText(f"Temporary disk: {disk/2**30:.2f} GiB · estimated working RAM: {ram/2**30:.2f} GiB (excluding GUI/OS)")
            r=t["rf"]
            sar=("Unavailable (inversion RF energy not modeled)" if p.family=="MP2RAGE" else "Unavailable (no absorption calibration)") if r["sar_w_kg"] is None else f"{r['sar_w_kg']:.5g} W/kg (calibrated average)"
            self.sar_info.setText(f"Peak B1: {r['b1_ut']:.3f} µT   |   B1+rms: {r['b1_rms_ut']:.3f} µT\nRF duty: {100*r['duty']:.2f}%\nAverage SAR: {sar}")
            message="; ".join(t["errors"]) if t["errors"] else f"Timing valid (continuous model) · minimum TR {t['min_tr_ms']:.2f} ms · Gread {t['readout_mt_m']:.2f} mT/m"
            warning=coverage_warning(p,self.scanner,h) if self.imported is None or self.scanner.phantom.kind=="pd_volume" else ""
            if p.family=="MP2RAGE":warning+=("\n" if warning else "")+"MP2RAGE: ideal inversion, periodic cycle and perfect transverse reset. Timeline displays a representative GRE kernel, not the complete inversion cycle."
            if h.simulation_engine in ("Bloch",AI_ENGINE) and h.bloch_encoding=="Steady-state FFT" and p.family in ("GRE","Spin Echo"):
                warning+=("\n" if warning else "")+"FFT Bloch assumes periodic steady state and complete transverse reset; ignores dummy scans and imperfect spoiling."
            if p.family=="Spin Echo" and h.bloch_decay=="Effective T2*":
                warning+=("\n" if warning else "")+"SE: effective T2* is irreversible; use Intrinsic T2 or Isochromats to model refocusing."
            if h.simulation_engine=="Analytical" and p.family!="GRE":
                warning+=("\n" if warning else "")+"Spin Echo/EPI require Bloch mode."
            if h.simulation_engine=="Analytical" and p.rf_shape not in ("Auto","Rectangular"):
                warning+=("\n" if warning else "")+"Analytical engine does not model the selected finite RF shape."
            q=self.scanner.phantom
            if getattr(q,"quantitative",False) and q.map_reference_b0_t is not None and abs(q.map_reference_b0_t-h.b0_t)>1e-6:
                warning+=("\n" if warning else "")+f"Quantitative maps attached at {q.map_reference_b0_t:g} T; measured relaxation is not automatically rescaled to {h.b0_t:g} T."
            if warning:message+="\n"+warning
            self.validation.setText(message); self.validation.setStyleSheet("color:"+("#ffae91" if t["errors"] else "#edc16e" if warning else "#85d4ba"))
            self._draw_sequence(p,t); self._update_fov(p); self._refresh_views()
        except Exception as exc:
            self.validation.setText(str(exc)); self.validation.setStyleSheet("color:#ffae91")
            self.scan_time_sidebar.setText("Estimated scanner time: invalid settings")

    def _sequence_plot_inputs(self,p,h):
        return sequence_view(p,h,self.seq_view.currentText(),self.seq_line.currentIndex())

    def _redraw_sequence_only(self,*args):
        if self._busy:return
        try:
            p,h=self._protocol(),self._hardware()
            self._draw_sequence(p,timing(p,h))
        except Exception as exc:
            self.seq_fig.clear();self.seq_fig.text(.03,.5,str(exc),color=FG);self.seq_canvas.draw_idle()

    def _expand_sequence(self):
        try:
            p,h=self._protocol(),self._hardware()
            view=self._sequence_plot_inputs(p,h)
            d=QtWidgets.QDialog(self);d.setWindowTitle("Scientific sequence timing");d.resize(1250,800)
            lay=QtWidgets.QVBoxLayout(d)
            fig,cv=canvas();toolbar=NavigationToolbar2QT(cv,d)
            lay.addWidget(toolbar);lay.addWidget(cv,1)
            draw_sequence(fig,p,view)
            b=QtWidgets.QPushButton("Close");b.clicked.connect(d.accept);lay.addWidget(b)
            cv.draw();d.exec()
        except Exception as exc:self._error("Sequence diagram",exc)

    def _draw_sequence(self,p,t):
        mp=p.family=="MP2RAGE"
        for idx in (2,3):self.seq_view.model().item(idx).setEnabled(mp)
        if not mp and self.seq_view.currentIndex()>1:
            blocked=self.seq_view.blockSignals(True);self.seq_view.setCurrentIndex(0);self.seq_view.blockSignals(blocked)
        self.seq_line.setEnabled(p.family!="EPI" and self.seq_view.currentIndex()!=2)
        view=self._sequence_plot_inputs(p,self._hardware())
        rows=draw_sequence(self.seq_fig,p,view)
        self.seq_toolbar.update()
        self.event_table.setRowCount(len(rows))
        for i,row in enumerate(rows):
            for j,value in enumerate(row):
                self.event_table.setItem(i,j,QtWidgets.QTableWidgetItem(f"{value:.4f}" if isinstance(value,(float,np.floating)) else str(value)))
        self.seq_canvas.draw_idle()

    def _build_scene(self):
        p,s=self.plotter,self.scanner; p.set_background(BG,top="#293d4d"); p.add_axes()
        bore=shell_mesh(s.bore_radius_m*1000,s.bore_radius_m*1000+95,s.display_bore_length_m*1000)
        self.bore=p.add_mesh(bore,color="#bdcbd5",opacity=.18,smooth_shading=True)
        self.rims=[]
        for z in (-250,250):
            self.rims.append(p.add_mesh(pv.Circle(radius=300,resolution=128).translate((0,0,z),inplace=False).extract_feature_edges(boundary_edges=True,feature_edges=False,manifold_edges=False,non_manifold_edges=False),
                color="#9ab0c2",line_width=3))
        self.sphere=p.add_mesh(pv.Sphere(radius=80,theta_resolution=72,phi_resolution=72),
            color="#4db7e4",opacity=.45,smooth_shading=True)
        self.fat_actor=p.add_mesh(pv.Sphere(radius=35,theta_resolution=64,phi_resolution=64),color="#f5bf54",opacity=.75,smooth_shading=True)
        self.fat_actor.SetVisibility(self.scanner.phantom.inner_radius_m>0)
        self.coils=[]
        for loop in s.receive.loops():
            tube=pv.lines_from_points(loop.points_m()*1000).tube(radius=1.2,n_sides=10)
            self.coils.append(p.add_mesh(tube,color="#d99348",smooth_shading=True))
        centers=np.asarray([l.center_m for l in s.receive.loops()])*1100
        self.labels=p.add_point_labels(centers,[f"{i:02d}" for i in range(1,17)],font_size=11,
            show_points=False,always_visible=True,text_color="white")
        self.labels.SetVisibility(False)
        p.add_mesh(pv.Arrow(start=(-185,0,-80),direction=(0,0,1),scale=150),color="#a4e7a1")
        p.add_point_labels([[-185.0,0.0,90.0]],["B0 +z"],show_points=False,font_size=12)
        self.fov_actor=None

    def _update_fov(self,p):
        bounds=tuple(v for f in p.fov_mm for v in (-f/2,f/2))
        mesh=pv.Box(bounds=bounds);mesh.points=mesh.points@rotation(p).T+np.asarray(p.center_mm)
        if self.fov_actor is not None:self.plotter.remove_actor(self.fov_actor,reset_camera=False,render=False)
        self.fov_actor=self.plotter.add_mesh(mesh,style="wireframe",color=ACC,
            line_width=2,opacity=.65,reset_camera=False,render=False)
        self.fov_actor.SetVisibility(self.fov_check.isChecked() and self.localizer_ready); self.plotter.render()

    def _reset_camera(self):
        self.plotter.camera_position=[(600,-750,450),(0,0,0),(0,0,1)]
        self.plotter.render()

    def _visibility(self,*args):
        for a in [self.bore,*self.rims]:a.SetVisibility(self.bore_check.isChecked())
        for i,a in enumerate(self.coils):
            a.SetVisibility(self.coil_check.isChecked())
            a.GetProperty().SetColor(*((1.,.85,.3) if self.channel.currentIndex()==i+1 else (.85,.57,.28)))
            a.GetProperty().SetOpacity(1 if self.channel.currentIndex() in (0,i+1) else .25)
        self.labels.SetVisibility(self.coil_check.isChecked() and self.label_check.isChecked())
        if self.fov_actor is not None:self.fov_actor.SetVisibility(self.fov_check.isChecked() and self.localizer_ready)
        alpha=self.opacity.value()/100; self.sphere.GetProperty().SetOpacity(alpha)
        self.fat_actor.GetProperty().SetOpacity(min(1.,alpha+.3))
        for actor,relative in self.brain_actors:actor.GetProperty().SetOpacity(min(1.,alpha*relative))
        if self.import_actor is not None:
            if self.imported.kind=="mesh":self.import_actor.GetProperty().SetOpacity(alpha)
            else:self._volume_opacity(self.import_actor,self.imported.clim,alpha)
        self.plotter.render()

    @staticmethod
    def _volume_opacity(actor,clim,alpha):
        lo,hi=clim; tf=actor.GetProperty().GetScalarOpacity(); tf.RemoveAllPoints()
        tf.AddPoint(lo,0); tf.AddPoint(lo+.1*(hi-lo),0); tf.AddPoint(lo+.5*(hi-lo),.18*alpha); tf.AddPoint(hi,.75*alpha); tf.Modified()

    def _bounds(self,foreground=False):
        if self.imported is None:
            r=self.scanner.phantom.radius_m*1000
            return np.array([[-r,r]]*3,dtype=float)
        d=self.imported.dataset
        if foreground and self.imported.kind=="volume":
            data=np.asarray(d.point_data["intensity"]).reshape(d.dimensions,order="F")
            mask=np.isfinite(data)&(data!=0)
            if mask.any():
                limits=[]
                for axis in range(3):
                    ids=np.flatnonzero(mask.any(axis=tuple(i for i in range(3) if i!=axis)))
                    limits.append((ids[0]-.5,ids[-1]+.5))
                corners=np.array(np.meshgrid(*limits,indexing="ij")).reshape(3,-1).T
                world=(corners*np.asarray(d.spacing))@np.asarray(d.direction_matrix).T+np.asarray(d.origin)
                return np.column_stack((world.min(axis=0),world.max(axis=0)))
        return np.asarray(d.bounds).reshape(3,2)

    def _refresh_views(self,*args):
        if self._busy or not self.localizer_ready:return
        try:p=self._protocol()
        except Exception:return
        bounds=self._bounds()
        for axis,(title,fig,cv,w) in self.planning.items():
            # Display horizontal then vertical axes; all views use scanner millimetres.
            u,v={0:(1,2),1:(0,2),2:(0,1)}[axis]
            c=np.asarray(p.center_mm); f=np.asarray(p.fov_mm)
            corners=fov_corners(p);pad=max(15,.10*max(p.fov_mm));lo=np.minimum(bounds[:,0],corners.min(axis=0))-pad; hi=np.maximum(bounds[:,1],corners.max(axis=0))+pad
            a=np.linspace(lo[u],hi[u],180); b=np.linspace(lo[v],hi[v],180)
            aa,bb=np.meshgrid(a,b); xyz=np.zeros((*aa.shape,3))
            xyz[...,axis]=w.value(); xyz[...,u]=aa; xyz[...,v]=bb
            fig.clear(); ax=fig.add_subplot(111)
            scout=self.scouts.get(axis)
            is_scout=scout is not None and abs(w.value()-scout[2])<.05
            style_axis(ax,f"{title} · {w.value():.1f} mm · "+("Bloch scout" if is_scout else "anatomical planning reference"))
            if is_scout:
                image,extent,_=scout
                ax.imshow(image.T,origin="lower",extent=extent,cmap="gray",vmin=0,vmax=max(float(image.max()),1e-12))
            elif self.imported is None:
                labels=self.scanner.phantom.tissue_labels(xyz*1e-3)
                values=np.choose(labels,[0.,.65,1.,.48,.76])
                ax.imshow(values,origin="lower",extent=[a[0],a[-1],b[0],b[-1]],cmap="gray",vmin=0,vmax=1)
            elif self.imported.kind=="volume":
                d=self.imported.dataset
                index=((xyz-np.asarray(d.origin))@np.asarray(d.direction_matrix))/np.asarray(d.spacing)
                data=np.asarray(d.point_data["intensity"]).reshape(d.dimensions,order="F")
                values=map_coordinates(data,np.moveaxis(index,-1,0),order=1,mode="constant",cval=0,prefilter=False)
                ax.imshow(values,origin="lower",extent=[a[0],a[-1],b[0],b[-1]],cmap="gray",vmin=self.imported.clim[0],vmax=self.imported.clim[1])
            else:
                origin=np.zeros(3); origin[axis]=w.value(); normal=np.eye(3)[axis]
                section=self.imported.dataset.slice(normal=normal,origin=origin)
                lines=section.lines; j=0
                while j<len(lines):
                    n=lines[j]; pts=section.points[lines[j+1:j+1+n]]
                    ax.plot(pts[:,u],pts[:,v],color=FG,lw=1); j+=n+1
            self._draw_fov_overlay(axis,ax,p)
            ax.axvline(self.planning[u][3].value(),color="#bbd08a",lw=.6,alpha=.7)
            ax.axhline(self.planning[v][3].value(),color="#bbd08a",lw=.6,alpha=.7)
            ax.set(xlim=(lo[u],hi[u]),ylim=(lo[v],hi[v]),aspect="equal",
                xlabel="XYZ"[u]+" (mm)",ylabel="XYZ"[v]+" (mm)")
            ax.xaxis.label.set_color(FG); ax.yaxis.label.set_color(FG); ax.xaxis.label.set_size(8); ax.yaxis.label.set_size(8)
            cv.draw_idle()

    def _workflow_update(self):
        registered=self.patient is not None;loaded=self.patient_loaded;ready=self.localizer_ready
        self.patient_info.setText(("Patient: "+self.patient["id"]+" · "+self.patient["exam"]) if registered else "No patient registered")
        self.load_patient_button.setEnabled(registered);self.demo_button.setEnabled(registered)
        self.localizer_button.setEnabled(loaded);self.scan_button.setEnabled(ready and (self.imported is None or self.scanner.phantom.kind=="pd_volume"))
        self.geometry_lock.setEnabled(ready);self.fit_button.setEnabled(ready);self.reset_angle.setEnabled(ready);self.follow_fov.setEnabled(ready)
        for pane in self.planning_panes.values():pane.setVisible(ready)
        self.plan_rows[1].setVisible(ready)
        if self.fov_actor is not None:self.fov_actor.SetVisibility(self.fov_check.isChecked() and ready)
        self.workflow_label.setText("4 · Drag FOV centre, edges, corners or rotation handle. Click outside to navigate; wheel changes slice." if ready else "3 · Run localizer to reveal planning planes." if loaded else "2 · Place patient in scanner (load phantom or PD maps)." if registered else "1 · Register patient / teaching case.")
        if ready and not getattr(self,"_previous_planning_ready",False):
            self.plan_split.setSizes([300,300])
            for w in self.plan_rows:w.setSizes([600,600])
        self._previous_planning_ready=ready
        self.plotter.render()

    def _patient_dialog(self):
        if self.worker or self.export_worker:return
        d=QtWidgets.QDialog(self);d.setWindowTitle("Register patient / teaching case")
        form=QtWidgets.QFormLayout(d)
        ident=QtWidgets.QLineEdit(self.patient["id"] if self.patient else "Demo-001")
        exam=QtWidgets.QLineEdit(self.patient["exam"] if self.patient else "Brain")
        age=QtWidgets.QSpinBox();age.setRange(0,120);age.setSpecialValueText("Not specified")
        if self.patient:age.setValue(self.patient.get("age",0))
        note=QtWidgets.QLabel("Use a pseudonymous case ID. These details stay in the local session; no patient metadata is embedded in MRI exports.")
        note.setWordWrap(True);form.addRow(note);form.addRow("Case ID",ident);form.addRow("Exam / region",exam);form.addRow("Age (optional)",age)
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok|QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(d.accept);buttons.rejected.connect(d.reject);form.addRow(buttons)
        if d.exec()!=QtWidgets.QDialog.DialogCode.Accepted:return
        if not ident.text().strip():self._error("Patient registration","Case ID is required.");return
        new=dict(id=ident.text().strip(),exam=exam.text().strip() or "MRI",age=age.value())
        self.patient=new;self.patient_loaded=False;self.localizer_ready=False;self._retain_saved_geometry=False;self.scouts={}
        if self.import_actor is not None:self.plotter.remove_actor(self.import_actor,reset_camera=False)
        self.import_actor=self.imported=None;self._clear_brain();self.sphere.SetVisibility(False);self.fat_actor.SetVisibility(False)
        self.model_info.setText("Scanner empty");self.prescan_signature=None
        self._workflow_update();self.visual.setCurrentIndex(0)
        self.side_status.setText("Patient registered. Place phantom / MRI maps in scanner.")

    def _patient_placed(self):
        self.patient_loaded=True;self.localizer_ready=False;self._retain_saved_geometry=False;self.scouts={};self.prescan_signature=None
        self._workflow_update();self.visual.setCurrentIndex(0)
        self.side_status.setText("Patient placed in scanner. Run a three-plane localizer.")

    def _place_demo(self):
        if self.patient is not None:self._load_builtin("sphere",35.)

    def _reset_orientation(self):
        if self.localizer_ready:self._apply_protocol(replace(self._protocol(),orientation_deg=(0.,0.,0.)))

    def _fit_fov(self):
        if not self.patient_loaded:return
        bounds=self._bounds(foreground=True);p=self._protocol()
        center=bounds.mean(axis=1)
        # Fit the oriented box around the anatomy; preserve 2D thickness/plane.
        q=replace(p,center_mm=tuple(center))
        ob=oriented_bounds(q,bounds)
        fov=np.maximum(5,np.ceil((np.ptp(ob,axis=1)+2*self.margin.value())/5)*5)
        if p.is_2d:
            fov[2]=p.fov_mm[2]
            normal=rotation(p)[:,2];center+=normal*((np.asarray(p.center_mm)-center)@normal)
        self._apply_protocol(replace(p,fov_mm=tuple(fov),center_mm=tuple(center)))
        self._busy=True
        try:
            for axis,(_,_,_,w) in self.planning.items():w.setValue(center[axis])
        finally:self._busy=False
        self._refresh_views()

    def _localizer(self):
        if not self.patient_loaded or self.worker or self.export_worker:return
        try:
            bounds=self._bounds(foreground=True)
            if self.imported is not None and self.scanner.phantom.kind!="pd_volume":
                self._localizer_complete({});self.side_status.setText("Planning-only phantom: geometric localizer (no MR signal model).");return
            self.progress.setValue(0);self.side_status.setText("Running three low-resolution Bloch scout acquisitions…")
            self.settings.setEnabled(False);self.sidebar.setEnabled(False)
            self.cancel_scan_button.setEnabled(True);self.cancel_scan_button.show()
            self.worker=ScoutThread(bounds,self.margin.value(),self._hardware(),self.scanner,self)
            self.worker.progress.connect(self.progress.setValue)
            self.worker.completed.connect(self._localizer_complete)
            self.worker.failed.connect(lambda msg:self._error("Localizer failed",msg))
            self.worker.cancelled.connect(lambda:self.side_status.setText("Localizer cancelled; previous planning state retained."))
            self.worker.finished.connect(self._scan_finished);self.worker.start()
        except Exception as exc:self._error("Localizer",exc)

    def _localizer_complete(self,scouts):
        first=not self.localizer_ready
        self.scouts=scouts;self.localizer_ready=True
        self._workflow_update()
        if first and not self._retain_saved_geometry:self._fit_fov()
        else:self._settings_changed()
        self._retain_saved_geometry=False
        if scouts:
            self._busy=True
            try:
                for axis,(_,_,_,w) in self.planning.items():w.setValue(scouts[axis][2])
            finally:self._busy=False
            self._refresh_views()
        self.progress.setValue(100);self.visual.setCurrentIndex(0)
        self.side_status.setText("Localizer complete · drag FOV to plan acquisition." if scouts else "Geometric planning localizer complete.")

    def _pick_pcfm(self,w,key):
        suffix="Python source (*.py)" if key=="pcfm_code_path" else "SafeTensors (*.safetensors)"
        name,_=QtWidgets.QFileDialog.getOpenFileName(self,"Select trusted local PCFM file",w.text(),suffix)
        if name:w.setText(name);self._settings_changed()

    def _require_bloch(self):
        if self.hwidgets["simulation_engine"].currentText()=="Analytical":
            self.hwidgets["simulation_engine"].setCurrentText("Bloch")

    def _import_phantom(self):
        if self.patient is None:return
        presets=Path(__file__).resolve().parents[1]/"phantoms"
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,"Load phantom or 3D volume",str(presets),
            "All supported (*.json *.nii *.nii.gz *.stl *.obj *.ply *.vtp *.vtk);;Quantitative built-in phantom (*.json);;NIfTI (*.nii *.nii.gz);;Meshes (*.stl *.obj *.ply *.vtp *.vtk)")
        if not path:return
        try:
            if path.lower().endswith(".json"):
                doc=json.loads(Path(path).read_text(encoding="utf-8-sig"))
                if doc.get("schema")!=1 or doc.get("phantom") not in ("sphere","brain"):
                    raise ValueError("Unsupported quantitative phantom descriptor.")
                radius=float(doc.get("inner_radius_mm",0))
                if radius not in (0.,35.):raise ValueError("Built-in sphere supports inner radius 0 or 35 mm.")
                self._load_builtin(doc["phantom"],radius)
            elif path.lower().endswith((".nii",".nii.gz")):
                frames=nifti_frames(path); frame=None
                if frames>1:
                    value,ok=QtWidgets.QInputDialog.getInt(self,"Select NIfTI frame",f"Choose a 3D frame (1–{frames}):",1,1,frames)
                    if not ok:return
                    frame=value-1
                self._load_model(lambda:load_nifti(path,frame),source={"kind":"volume","path":path,"frame":frame})
            else:
                unit,ok=QtWidgets.QInputDialog.getItem(self,"Mesh units","Source coordinate units:",["mm","cm","m"],0,False)
                if ok:self._load_model(lambda:load_mesh(path,unit),source={"kind":"mesh","path":path,"unit":unit})
        except Exception as exc:self._error("Import",exc)

    def _clear_brain(self):
        for actor,_ in self.brain_actors:self.plotter.remove_actor(actor,reset_camera=False,render=False)
        self.brain_actors=[]

    def _attach_relaxation_maps(self):
        if self.imported is None or self.imported.kind!="volume":
            self._error("Quantitative maps","First load a registered PD or M0 NIfTI.");return
        d=QtWidgets.QDialog(self);d.setWindowTitle("Registered quantitative relaxation maps")
        layout=QtWidgets.QFormLayout(d)
        note=QtWidgets.QLabel("Use quantitative PD/M0 as the source image, not T1w/T2w. Maps must be registered to it. T1 and either T2 or T2* required. Missing T2* uses R2 plus a uniform reference R2prime; missing T2 uses max(uniform T2, T2*). Invalid or inconsistent map voxels are excluded.")
        note.setWordWrap(True);layout.addRow(note)
        entries=[]
        for key,label in (("T1","T1 / R1"),("T2","T2 / R2 (optional)"),("T2star","T2* / R2* (optional)")):
            row=QtWidgets.QHBoxLayout(); field=QtWidgets.QLineEdit(); row.addWidget(field)
            pick=QtWidgets.QPushButton("Browse…");row.addWidget(pick)
            def choose(checked=False,w=field):
                path,_=QtWidgets.QFileDialog.getOpenFileName(d,"Select registered map","","NIfTI (*.nii *.nii.gz)")
                if path:w.setText(path)
            pick.clicked.connect(choose)
            unit=QtWidgets.QComboBox();unit.addItems(["ms","s","s^-1"]);row.addWidget(unit)
            layout.addRow(label,row);entries.append((key,field,unit))
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok|QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(d.accept);buttons.rejected.connect(d.reject);layout.addRow(buttons)
        if d.exec()!=QtWidgets.QDialog.DialogCode.Accepted:return
        try:
            src=[dict(parameter=k,path=w.text().strip(),unit=u.currentText()) for k,w,u in entries if w.text().strip()]
            q=PDVolume.from_model(self.imported,*relaxation_defaults(self._hardware().b0_t)).with_relaxation_maps(self.imported,src,self._hardware().b0_t)
            self.scanner=replace(self.scanner,phantom=q)
            self._require_bloch()
            self.model_info.setText(f"{self.imported.name}\nPD + quantitative relaxation maps · valid PD coverage {100*q.valid_pd_fraction:.1f}%")
            self._patient_placed();self._settings_changed()
            self.side_status.setText("Voxelwise relaxation maps attached. Use measured field strength; source PD amplitude is normalized.")
        except Exception as exc:self._error("Quantitative maps",exc)

    def _edit_pd_relaxation(self):
        if self.scanner.phantom.kind!="pd_volume":
            self._error("Relaxation","Load an imported NIfTI as a PD proxy first.");return
        q=self.scanner.phantom
        if q.quantitative:
            self._error("Relaxation","Reattach the quantitative maps to change relaxation properties.");return
        if q.heterogeneous:
            self._error("Relaxation","This phantom uses separate CSF, GM and WM properties, not uniform relaxation. Select Field-dependent or Fixed 3T in General / System.");return
        d=QtWidgets.QDialog(self);d.setWindowTitle("Uniform PD proxy relaxation")
        f=QtWidgets.QFormLayout(d); ws=[]
        for label,val in zip(("T1 (ms)","T2 (ms)","T2* (ms)"),(q.t1_s,q.t2_s,q.t2star_s)):
            w=spin(.1,10000,val*1000,5,2);f.addRow(label,w);ws.append(w)
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok|QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(d.accept);buttons.rejected.connect(d.reject);f.addRow(buttons)
        if d.exec()!=QtWidgets.QDialog.DialogCode.Accepted:return
        t1,t2,t2s=[w.value()/1000 for w in ws]
        if not 0<t2s<=t2 or t1<=0:self._error("Relaxation","Require T1 > 0 and 0 < T2* <= T2.");return
        self.scanner=replace(self.scanner,phantom=replace(q,t1_s=t1,t2_s=t2,t2star_s=t2s))
        self.model_info.setText(f"{self.imported.name}\nRelative PD proxy · T1 {t1*1000:g}, T2 {t2*1000:g}, T2* {t2s*1000:g} ms")
        self._settings_changed()

    def _choose_pd_proxy(self,model,source=None):
        if model.kind!="volume":return None
        paths=discover_icbm_maps(source["path"]) if source and source.get("path") else None
        if paths:
            answer=QtWidgets.QMessageBox.question(self,"ICBM152 tissue probability maps detected",
                "Matching CSF, GM and WM maps found. Use a spatially heterogeneous tissue phantom?\n\n"
                "Yes: separate tissue spin populations with representative PD/T1/T2/T2* (recommended for contrast). PD-weighted image is used for planning only.\n"
                "No: continue to uniform PD proxy options.",QtWidgets.QMessageBox.StandardButton.Yes|QtWidgets.QMessageBox.StandardButton.No,QtWidgets.QMessageBox.StandardButton.Yes)
            if answer==QtWidgets.QMessageBox.StandardButton.Yes:
                return PDVolume.from_model(model,*relaxation_defaults(self._hardware().b0_t)).with_tissue_maps(model,paths)
        answer=QtWidgets.QMessageBox.question(self,"Use image as relative proton density?",
            "Load for planning only, or use intensity as a relative proton-density proxy for H1 GRE?\n\n"
            "A PD-weighted MRI is not a quantitative PD map. Coil shading and acquisition contrast may be present. "
            "This mode assumes spatially uniform relaxation and no tissue-specific chemical shift.\n\n"
            "Yes: configure proxy relaxation. No: planning only.",
            QtWidgets.QMessageBox.StandardButton.Yes|QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No)
        if answer!=QtWidgets.QMessageBox.StandardButton.Yes:return None
        d=QtWidgets.QDialog(self); d.setWindowTitle("PD proxy relaxation assumptions")
        form=QtWidgets.QFormLayout(d)
        info=QtWidgets.QLabel("Illustrative uniform values, not inferred from the source image.")
        info.setWordWrap(True); form.addRow(info)
        values=[]
        for label,default in zip(("T1 (ms)","T2 (ms)","T2* (ms)"),[x*1000 for x in relaxation_defaults(self._hardware().b0_t)]):
            w=spin(.1,10000,default,5,2); form.addRow(label,w); values.append(w)
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok|QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(d.accept); buttons.rejected.connect(d.reject); form.addRow(buttons)
        if d.exec()!=QtWidgets.QDialog.DialogCode.Accepted:return None
        return PDVolume.from_model(model,*[w.value()/1000 for w in values])

    def _load_model(self,loader,source=None,restore=False):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            model=loader(); alpha=self.opacity.value()/100
            if restore:
                vals=source.get("relaxation_s")
                restored_proxy=PDVolume.from_model(model,*vals) if vals is not None else None
                if restored_proxy is not None and source.get("fraction_paths"):
                    restored_proxy=restored_proxy.with_tissue_maps(model,source["fraction_paths"])
                if restored_proxy is not None and source.get("relaxation_sources"):
                    restored_proxy=restored_proxy.with_relaxation_maps(model,source["relaxation_sources"],source.get("map_reference_b0_t"))
            if model.kind=="mesh":actor=self.plotter.add_mesh(model.dataset,color="#55c8ef",opacity=alpha,smooth_shading=True,reset_camera=False)
            else:
                # A GPU/VTK volume-rendering error must not prevent use of
                # the orthogonal planning slices or the CPU acquisition model.
                actor=None
                try:
                    actor=self.plotter.add_volume(model.dataset,scalars="intensity",cmap="gray",clim=model.clim,opacity="linear",show_scalar_bar=False,reset_camera=False,shade=False,name="imported_volume")
                    self._volume_opacity(actor,model.clim,alpha)
                except Exception as exc:
                    self.plotter.remove_actor("imported_volume",reset_camera=False,render=False)
                    actor=None
                    self.statusBar().showMessage(f"3D volume rendering unavailable; orthogonal slices retained: {exc}")
            if self.import_actor is not None and self.import_actor is not actor:self.plotter.remove_actor(self.import_actor,reset_camera=False)
            self._clear_brain()
            self.imported,self.import_actor=model,actor; self.sphere.SetVisibility(False); self.fat_actor.SetVisibility(False)
            self.phantom_source=dict(source or {"kind":model.kind})
            self.scanner=replace(self.scanner,phantom=WaterSphere(inner_radius_m=.035))
            self.model_info.setText(f"{model.name}\n{model.description}\nPlanning only: tissue maps pending.")
            self._patient_placed()
            self._settings_changed(); self.plotter.render()
            QtWidgets.QApplication.restoreOverrideCursor()
            try:
                proxy=restored_proxy if restore else self._choose_pd_proxy(model,source)
                if proxy is not None:
                    self.scanner=replace(self.scanner,phantom=proxy)
                    self.model_info.setText(f"{model.name}\n{model.description}\n"+("PD + voxelwise relaxation maps" if proxy.quantitative else "ICBM tissue model · separate CSF / GM / WM populations" if proxy.heterogeneous else f"Relative PD proxy · T1 {proxy.t1_s*1000:g}, T2 {proxy.t2_s*1000:g}, T2* {proxy.t2star_s*1000:g} ms"))
                    self._settings_changed()
                    self.side_status.setText("Heterogeneous brain phantom ready." if proxy.heterogeneous else "PD proxy ready for H1 scan. Run localizer if needed.")
            except Exception as exc:
                if restore:raise
                self._error("PD proxy unavailable; planning image retained",exc)
            finally:QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            return True
        except Exception as exc:
            if restore:raise
            self._error("Import",exc)
            return False
        finally:QtWidgets.QApplication.restoreOverrideCursor()

    def _load_builtin(self,kind,radius):
        if self.import_actor is not None:self.plotter.remove_actor(self.import_actor,reset_camera=False)
        self.imported=self.import_actor=None; self._clear_brain()
        self.scanner=replace(self.scanner,phantom=WaterSphere(inner_radius_m=radius/1000,kind=kind))
        self.phantom_source={"kind":kind,"radius_mm":radius}
        self.sphere.SetVisibility(kind=="sphere")
        self.fat_actor.SetVisibility(kind=="sphere" and radius>0)
        if kind=="brain":
            grid=pv.ImageData(dimensions=(81,81,81),spacing=(2.,2.,2.),origin=(-80.,-80.,-80.))
            labels=self.scanner.phantom.tissue_labels(grid.points*1e-3)
            for label,color,alpha in [(2,"#eab65d",.35),(3,"#a3b6c8",.65),(4,"#e0e2d9",.85),(1,"#4db7e4",1.9)]:
                grid.point_data["region"]=(labels==label).astype(np.float32)
                surface=grid.contour([.5],scalars="region")
                if surface.n_points:
                    actor=self.plotter.add_mesh(surface,color=color,opacity=min(1.,self.opacity.value()/100*alpha),
                        smooth_shading=True,reset_camera=False,name=f"brain_{label}")
                    self.brain_actors.append((actor,alpha))
            self.model_info.setText("Synthetic brain · fatty shell, gray/white matter and water ventricles")
        else:
            self.model_info.setText("Water Ø 160 mm · fat-like core Ø 70 mm" if radius else "Pure water sphere · Ø 160 mm")
        self._patient_placed()
        self._settings_changed(); self.plotter.render()

    def _draw_fov_overlay(self,axis,ax,p):
        for artist in self.planning_overlays.get(axis,[]):
            if artist.axes is ax:
                try:artist.remove()
                except ValueError:pass
        u,v=AXES[axis];corners=fov_corners(p);q=corners[:,[u,v]]
        hull=ConvexHull(q);outline=q[hull.vertices]
        w=self.planning[axis][3].value(); intersects=corners[:,axis].min()-1e-5<=w<=corners[:,axis].max()+1e-5
        poly=Polygon(outline,closed=True,facecolor=ACC,alpha=.07,edgecolor="none");ax.add_patch(poly)
        border=Polygon(outline,closed=True,fill=False,edgecolor=ACC,lw=.8,linestyle="--",alpha=.7);ax.add_patch(border)
        cut=slice_polygon(p,axis,w)
        section=Polygon(cut if len(cut)>1 else [[0,0],[0,0]],closed=True,fill=False,edgecolor=ACC,lw=1.6,visible=len(cut)>1);ax.add_patch(section)
        handles,rot=face_handles(p,axis)
        h=np.array(list(handles.values())); dots=ax.plot(h[:,0],h[:,1],"s",ms=5,mfc="#d7f8ff",mec=ACC,lw=0,zorder=6)[0]
        top=handles[(0,1)];stem=ax.plot([top[0],rot[0]],[top[1],rot[1]],color=ACC,lw=1,zorder=6)[0]
        knob=ax.plot(*rot,"o",ms=6,color="#ffc57a",zorder=7)[0]
        c=np.asarray(p.center_mm)[[u,v]];centre=ax.plot(*c,"+",ms=9,mew=1.4,color=ACC,zorder=7)[0]
        self.planning_overlays[axis]=[poly,border,section,dots,stem,knob,centre]

    def _planning_click(self,event,axis):
        if not self.localizer_ready or self.worker or event.inaxes is None or event.xdata is None or event.ydata is None or event.button!=1:return
        p=self._protocol();point=np.array([event.xdata,event.ydata]);u,v=AXES[axis]
        if getattr(event,"dblclick",False):
            self.settings.setCurrentIndex(next(i for i in range(self.settings.count()) if self.settings.tabText(i)=="Resolution / Geometry"));return
        handles,rot=face_handles(p,axis);trans=event.inaxes.transData
        dist=lambda q:np.linalg.norm(trans.transform(q)-np.array([event.x,event.y]))
        key=min(handles,key=lambda k:dist(handles[k]))
        if dist(rot)<=11:mode="rotate"
        elif dist(handles[key])<=10:mode=key
        else:
            c,b,dims=planar_box(p,axis);local=np.linalg.solve(b,point-c);half=np.asarray(p.fov_mm)[dims]/2
            # Detect edges along their full length, not only midpoint handles.
            mode=None
            for i in (0,1):
                sign=1 if local[i]>=0 else -1
                edge=np.array(local);edge[i]=sign*half[i]
                if abs(local[1-i])<=half[1-i] and dist(c+b@edge)<=8:
                    m=[0,0];m[i]=sign;mode=tuple(m);break
            if mode is None and np.all(np.abs(local)<=half):mode="move"
        if mode is not None:
            self._planning_drag=(axis,p,point,mode,event.inaxes)
            return
        self._busy=True
        try:
            self.planning[u][3].setValue(event.xdata);self.planning[v][3].setValue(event.ydata)
        finally:self._busy=False
        self._refresh_views()

    def _planning_motion(self,event,axis):
        state=self._planning_drag
        if state is None or state[0]!=axis:return
        _,p,start,mode,ax=state
        if event.x is None or event.y is None:return
        pos=ax.transData.inverted().transform((event.x,event.y))
        q=edit_geometry(p,axis,pos,start,mode,self.geometry_lock.currentText())
        self._busy=True
        try:
            for key in ("fov_mm","center_mm","matrix","orientation_deg"):
                for widget,value in zip(self.pwidgets[key],getattr(q,key)):widget.setValue(value)
            q=self._protocol()
            self.resolution.setText(" × ".join(f"{x:.3f}" for x in q.voxel_mm))
        finally:self._busy=False
        for a,(_,fig,cv,_) in self.planning.items():
            if fig.axes:self._draw_fov_overlay(a,fig.axes[0],q);cv.draw_idle()
        if time.monotonic()-self._last_drag_render>.05:
            self._update_fov(q);self._last_drag_render=time.monotonic()

    def _planning_release(self,event,axis):
        if self._planning_drag is None or self._planning_drag[0]!=axis:return
        self._planning_drag=None
        if self.follow_fov.isChecked():
            self._busy=True
            try:
                for a,(_,_,_,w) in self.planning.items():w.setValue(self._protocol().center_mm[a])
            finally:self._busy=False
        self._settings_changed()

    def _planning_scroll(self,event,axis):
        if not self.localizer_ready or self._planning_drag is not None:return
        w=self.planning[axis][3];w.setValue(w.value()+event.step*w.singleStep())

    def _load_protocol(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,"Load protocol","","MRI Digital Twin protocol (*.json)")
        if path:
            try:
                p=load_protocol(path)
                self.current_preset=next((x for x in sorted(PRESET_NAMES,key=len,reverse=True) if p.name.startswith(x)),p.family if p.family!="GRE" else "ME-GRE")
                self.preset_select.setCurrentText(self.current_preset)
                if p.family!="GRE":self._require_bloch()
                self._apply_protocol(p); self.side_status.setText("Protocol loaded.")
            except Exception as exc:self._error("Protocol load",exc)

    def _save_protocol(self):
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,"Save protocol","ME_GRE.json","Protocol (*.json)")
        if path:
            try:
                p=self._protocol(); timing(p,self._hardware())
                save_protocol(Path(path).with_suffix(".json"),p); self.side_status.setText("Protocol saved.")
            except Exception as exc:self._error("Protocol save",exc)

    def _save_session(self):
        if not self.patient_loaded:self._error("Save configuration","Place a patient or phantom first.");return
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,"Save complete configuration","MRI_session.json","MRI session (*.json)")
        if not path:return
        try:
            spec=dict(self.phantom_source)
            if self.scanner.phantom.kind=="pd_volume":
                q=self.scanner.phantom; spec["relaxation_s"]=[q.t1_s,q.t2_s,q.t2star_s]
                if q.heterogeneous:spec["fraction_paths"]=list(q.fraction_paths)
                else:spec.pop("fraction_paths",None)
                if q.quantitative:
                    spec["relaxation_sources"]=list(q.relaxation_sources);spec["map_reference_b0_t"]=q.map_reference_b0_t
                else:
                    spec.pop("relaxation_sources",None);spec.pop("map_reference_b0_t",None)
            elif self.imported is not None:spec.pop("relaxation_s",None)
            view=dict(slices={str(k):w.value() for k,(_,_,_,w) in self.planning.items()},
                bore=self.bore_check.isChecked(),coils=self.coil_check.isChecked(),labels=self.label_check.isChecked(),
                fov=self.fov_check.isChecked(),channel=self.channel.currentIndex(),opacity=self.opacity.value(),
                margin=self.margin.value(),camera=[list(x) for x in self.plotter.camera_position],
                settings_tab=self.settings.currentIndex(),split=self.split.sizes(),pulseq=self.pulseq_state,
                main_split=self.main_split.sizes(),plan_split=self.plan_split.sizes(),plan_rows=[w.sizes() for w in self.plan_rows],
                sequence_split=self.sequence_split.sizes(),localizer_ready=self.localizer_ready,geometry_lock=self.geometry_lock.currentText())
            write_session(Path(path).with_suffix(".json"),self._protocol(),self._hardware(),spec,view,self.current_preset,self.auto_field.isChecked())
            self.side_status.setText("Complete configuration saved (source phantom referenced, no acquisition data).")
        except Exception as exc:self._error("Save configuration",exc)

    def _load_session(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,"Load complete configuration","","MRI session (*.json)")
        if not path:return
        try:
            p,h,spec,view,preset,auto=read_session(path)
            # Reject unsupported editor values instead of silently clipping.
            for key,w in self.hwidgets.items():
                x=getattr(h,key)
                if isinstance(w,QtWidgets.QComboBox):
                    if w.findText(x)<0:raise ValueError(f"Unknown setting {key}: {x}")
                elif not isinstance(w,QtWidgets.QLineEdit) and not w.minimum()<=x<=w.maximum():raise ValueError(f"Hardware setting {key} out of range.")
            self._busy=True
            try:
                self._last_field=h.b0_t
                self.auto_field.setChecked(False)
                for key,w in self.hwidgets.items():
                    x=getattr(h,key)
                    if isinstance(w,QtWidgets.QComboBox):w.setCurrentText(x)
                    elif isinstance(w,QtWidgets.QLineEdit):w.setText(x)
                    else:w.setValue(x)
                self.current_preset=preset; self.preset_select.setCurrentText(preset);self.pulseq_state=view.get("pulseq")
                self._calibration_identity=None
                self.patient=dict(id="Restored case",exam="MRI",age=0)
                if spec["kind"] in ("sphere","brain"):self._load_builtin(spec["kind"],float(spec.get("radius_mm",0)))
                else:
                    loader=(lambda:load_nifti(spec["path"],spec.get("frame"))) if spec["kind"]=="volume" else (lambda:load_mesh(spec["path"],spec["unit"]))
                    self._load_model(loader,source=spec,restore=True)
            finally:self._busy=False
            self._calibration_identity=None
            self._apply_protocol(p)
            self.auto_field.setChecked(auto)
            self._busy=True
            try:
                for k,(_,_,_,w) in self.planning.items():w.setValue(view["slices"][str(k)])
                for key,w in (("bore",self.bore_check),("coils",self.coil_check),("labels",self.label_check),("fov",self.fov_check)):w.setChecked(view[key])
                self.channel.setCurrentIndex(view["channel"]);self.opacity.setValue(view["opacity"])
                self.margin.setValue(view["margin"]);self.plotter.camera_position=view["camera"]
                self.settings.setCurrentIndex(view["settings_tab"]);self.split.setSizes(view["split"])
                for key,w in (("main_split",self.main_split),("plan_split",self.plan_split),("sequence_split",self.sequence_split)):
                    if key in view:w.setSizes(view[key])
                for w,sizes in zip(self.plan_rows,view.get("plan_rows",[])):w.setSizes(sizes)
            finally:self._busy=False
            self.localizer_ready=False;self._retain_saved_geometry=True;self.geometry_lock.setCurrentText(view.get("geometry_lock","Lock matrix"));self._workflow_update()
            self._settings_changed();self._visibility();self.visual.setCurrentIndex(0)
            self.side_status.setText("Configuration restored; run localizer. Scout images and scan history are not embedded.")
        except Exception as exc:self._error("Load configuration",exc)

    def _pulseq_workbench(self):
        if not self.patient_loaded:self._error("Pulseq","Place a patient or phantom first.");return
        if self.imported is not None and self.scanner.phantom.kind!="pd_volume":
            self._error("Pulseq","Use a scannable phantom first.");return
        try:
            from .pulseq_workbench import PulseqDialog
            d=PulseqDialog(self._protocol(),self._hardware(),self.scanner,self,state=self.pulseq_state); d.exec()
            self.pulseq_state=d.state()
        except Exception as exc:self._error("Pulseq workbench",exc)

    def _prescan_key(self,p,h):
        return (id(self.scanner.phantom),p.fov_mm,p.center_mm,p.orientation_deg,p.matrix,h.b0_t,h.nucleus,h.carrier_offset_hz,h.uniform_b0_offset_hz,h.shim_mode,
            tuple(getattr(h,k) for k in ("b0_x_ppm","b0_y_ppm","b0_z_ppm","b0_z2_ppm","b0_xy_ppm","b0_local_ppm","shim_zero_ppm","shim_x_ppm","shim_y_ppm","shim_z_ppm","shim_z2_ppm","shim_xy_ppm","b1_scale","b1_x_pct")))

    def _prescan_write(self,values):
        self._busy=True
        try:
            for k,val in values.items():
                w=self.hwidgets[k]
                if isinstance(w,QtWidgets.QComboBox):w.setCurrentText(val)
                else:w.setValue(val)
        finally:self._busy=False
        self._settings_changed()

    def _prescan_example(self):
        self._prescan_write(dict(uniform_b0_offset_hz=18.,b0_x_ppm=.12,b0_y_ppm=-.09,b0_z_ppm=.08,b0_z2_ppm=.035,b0_xy_ppm=.025,b0_local_ppm=.025,b1_scale=.93,b1_x_pct=5.,shim_mode="Off"))
        self._prescan_reset()

    def _prescan_reset(self,checked=False):
        self.prescan_signature=None;self.prescan_iterations=0
        self._prescan_write(dict(shim_mode="Off",carrier_offset_hz=0.,shim_zero_ppm=0.,shim_x_ppm=0.,shim_y_ppm=0.,shim_z_ppm=0.,shim_z2_ppm=0.,shim_xy_ppm=0.))
        self.prescan_status.setText("Prescan reset — measure or adjust.");self.prescan_status.setStyleSheet("")

    def _prescan_measure(self):
        try:
            p,h=self._protocol(),self._hardware()
            if self.imported is not None and self.scanner.phantom.kind!="pd_volume":raise ValueError("A scannable phantom is required.")
            stats=measure(p,h,self.scanner.phantom)
            ready=readiness(stats,self.prescan_std.value(),self.prescan_freq.value(),self.prescan_tx.value())
            self.prescan_signature=self._prescan_key(p,h)
            self.prescan_status.setText(f"Iteration {self.prescan_iterations} | frequency {stats['mean_hz']:+.2f} Hz {'OK' if ready[0] else 'ADJUST'} | B0 std {stats['std_hz']:.2f} Hz {'OK' if ready[1] else 'ADJUST'} | B1+ mean {stats['b1_mean']:.3f} {'OK' if ready[2] else 'ADJUST'} | "+("READY" if all(ready) else "NOT READY"))
            self.prescan_status.setStyleSheet("color:#72dba9" if all(ready) else "color:#ffc57a")
        except Exception as exc:self._error("Prescan",exc)

    def _prescan_step(self):
        try:
            p,h=self._protocol(),self._hardware()
            if self.imported is not None and self.scanner.phantom.kind!="pd_volume":raise ValueError("A scannable phantom is required.")
            values=adjust(p,h,self.scanner.phantom,self.prescan_order.currentText(),self.prescan_gain.value())
            self._prescan_write(values);self.prescan_iterations+=1;self._prescan_measure()
        except Exception as exc:self._error("Prescan",exc)

    def _process_gre(self):
        if self.result is None or self.worker is not None or self.export_worker is not None:return
        from .postprocess import ProcessingDialog
        d=ProcessingDialog(self.result,self);d.exec()
        for title,key in (("CLEAR-SWI","clearswi"),("QSM (ppm)","qsm_ppm")):
            if key in self.result and self.result_map.findText(title)<0:self.result_map.addItem(title)
        self._draw_result()

    def _scan(self):
        if self.worker is not None or self.export_worker is not None:return
        if not self.localizer_ready:self._error("Scan planning","Register, place patient and run localizer first.");return
        try:
            if self.imported is not None and self.scanner.phantom.kind!="pd_volume":raise ValueError("Planning-only model. Reload a NIfTI and choose relative PD proxy, or load a built-in quantitative phantom.")
            p,h=self._protocol(),self._hardware(); effective=preview_protocol(p,h.ai_preview_matrix) if h.simulation_engine==AI_ENGINE else p
            eh=preview_hardware(h) if h.simulation_engine==AI_ENGINE else h
            t=validate_preview(effective,eh,self.scanner)
            if self.prescan_signature is not None and self.prescan_signature!=self._prescan_key(p,h):
                answer=QtWidgets.QMessageBox.question(self,"Prescan changed","FOV or field settings changed since prescan. Scan with current settings anyway?")
                if answer!=QtWidgets.QMessageBox.StandardButton.Yes:return
            if t["coverage_warning"]:
                answer=QtWidgets.QMessageBox.warning(self,"FOV coverage",t["coverage_warning"]+"\n\nProceed with scan?",QtWidgets.QMessageBox.StandardButton.Yes|QtWidgets.QMessageBox.StandardButton.No,QtWidgets.QMessageBox.StandardButton.Yes)
                if answer!=QtWidgets.QMessageBox.StandardButton.Yes:return
            if h.simulation_engine in ("Bloch",AI_ENGINE):
                work=estimate_work(effective,eh,self.scanner)
                if (h.bloch_encoding=="Direct" or p.family=="EPI") and work["spin_adc_upper"]>1e9:
                    answer=QtWidgets.QMessageBox.question(self,"Computationally intensive Bloch scan",
                        f"Up to {work['spin_upper']:,} spins and {work['spin_adc_upper']:.3g} spin/sample contributions before 16-channel summation. "
                        "A direct 3D scan may take substantially longer than the nominal scanner time. Continue?\n\n"
                        "For testing, use a small 2D matrix, fewer subvoxel samples or Analytical mode.",
                        QtWidgets.QMessageBox.StandardButton.Yes|QtWidgets.QMessageBox.StandardButton.No,QtWidgets.QMessageBox.StandardButton.No)
                    if answer!=QtWidgets.QMessageBox.StandardButton.Yes:return
        except Exception as exc:self._error("Cannot scan",exc);return
        if h.simulation_engine==AI_ENGINE and h.pcfm_code_path and h.pcfm_checkpoint:
            code=Path(h.pcfm_code_path).expanduser()
            if code.is_file():
                identity=(str(code.resolve()),code.stat().st_mtime_ns)
                if self._trusted_pcfm!=identity:
                    confirm=QtWidgets.QMessageBox.question(self,"Trust local PCFM source?",
                        "PCFM model.py is executable Python from a third-party project. Only continue if you downloaded and trust the official SCCH source. Otherwise the scan will use the Bloch preview without AI.")
                    if confirm==QtWidgets.QMessageBox.StandardButton.Yes:self._trusted_pcfm=identity
                    else:h=replace(h,pcfm_code_path="<disabled for this acquisition>",pcfm_checkpoint="<disabled>")
        self.progress.setValue(0); self.side_status.setText(f"Simulating {h.simulation_engine} {p.family}…")
        self.cancel_scan_button.setEnabled(True); self.cancel_scan_button.show()
        self.settings.setEnabled(False); self.sidebar.setEnabled(False)
        self._scan_started=time.monotonic()
        self.worker=ScanThread(p,h,self.scanner,self)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.completed.connect(self._scan_complete)
        self.worker.failed.connect(lambda msg:self._error("Scan failed",msg))
        self.worker.cancelled.connect(lambda:self.side_status.setText("Scan cancelled. Previous completed result retained."))
        self.worker.finished.connect(self._scan_finished); self.worker.start()

    def _scan_complete(self,result):
        entry,evicted=self.history.add(result,max(0.,time.monotonic()-self._scan_started) if self._scan_started else 0.,self.patient["id"] if self.patient else "Unregistered")
        self._activate_result(result)
        for e in evicted:self.comparison.remove(e.id);e.result.close()
        self._refresh_history()
        if self.comparison.panes["Left"].entry is None:self.comparison.assign("Left",entry.id)
        elif self.comparison.panes["Right"].entry is None:self.comparison.assign("Right",entry.id)
        ai=entry.metadata.get("ai_assisted")
        if ai:self.side_status.setText(f"AI preview · matrix {ai['preview_matrix']} · {ai.get('status','Bloch fallback')} · {ai.get('accepted',0)} accepted PCFM trajectories. "+ai.get("detail",""))

    def _refresh_history(self):
        self.history_list.clear()
        for e in self.history.entries:
            item=QtWidgets.QListWidgetItem(e.label)
            item.setData(QtCore.Qt.ItemDataRole.UserRole,e.id)
            item.setToolTip(f"{e.patient} · {e.label} · {e.seconds:.1f} s runtime · {e.metadata['engine']}")
            self.history_list.addItem(item)

    def _history_open(self,item):
        if self.worker or self.export_worker:return
        e=self.history.get(item.data(QtCore.Qt.ItemDataRole.UserRole))
        if e:self._activate_result(e.result)

    def _open_compare(self):
        self.visual.setCurrentIndex(self.compare_tab);self.comparison.draw()

    def _history_remove(self):
        if self.worker or self.export_worker:return
        item=self.history_list.currentItem()
        if item is None:return
        e=self.history.get(item.data(QtCore.Qt.ItemDataRole.UserRole))
        if e is None:return
        self.comparison.remove(e.id);self.history.entries.remove(e)
        if self.result is e.result:
            self.result=None;self._result_layout=None
            self.result_fig.clear();self.result_canvas.draw_idle()
            self.export_button.setEnabled(False);self.process_button.setEnabled(False)
            if self.history.entries:self._activate_result(self.history.entries[0].result)
        e.result.close();self._refresh_history()

    def _activate_result(self,result):
        self._result_updating=True
        try:
            self.result=result
            shape=result["complex_image"].shape[1:]
            self.voxel=tuple(n//2 for n in shape); self.kspace_z=shape[2]//2
            self._result_press=None; self._result_layout=None
            self.result_mode="overview"
            for key,b in self.result_buttons.items():b.setChecked(key=="overview")
            self.result_plane.setEnabled(shape[2]>1)
            meta=json.loads(str(result["metadata"]));ori=meta["protocol"].get("orientation_deg",(0,0,0))
            self.result_hint.setText("Oblique acquisition: view names refer to logical read/phase/slice axes. Drag crosshair; scroll changes slice." if any(ori) else "Click panel to enlarge. Drag crosshair to navigate; wheel changes slice.")
            if shape[2]==1:self.result_plane.setCurrentIndex(0)
            pd_label="Relative PD proxy"
            pd_index=self.result_map.findText(pd_label)
            if "relative_pd_map" in result and pd_index<0:self.result_map.addItem(pd_label)
            elif "relative_pd_map" not in result and pd_index>=0:self.result_map.removeItem(pd_index)
            for title,key in (("T1 (ms)","t1_map_s"),("T2 (ms)","t2_map_s"),("T2* (ms)","t2star_map_s"),("ACS mask","acs_mask"),("MP2RAGE UNI","mp2rage_uni"),("CLEAR-SWI","clearswi"),("QSM (ppm)","qsm_ppm")):
                ix=self.result_map.findText(title)
                if key in result and ix<0:self.result_map.addItem(title)
                elif key not in result and ix>=0:self.result_map.removeItem(ix)
            self.kspace_view.setCurrentIndex(0); self.kspace_view.setEnabled("reconstructed_kspace" in result)
            # Fixed window across echoes, computed over material voxels in slabs
            # to avoid allocating another entire 4D array.
            labels=result["tissue_labels"]
            peak=0.
            for e in range(len(result["te_ms"])):
                for z in range(shape[2]):
                    mask=labels[:,:,z]!=0
                    if mask.any():peak=max(peak,float(result["magnitude"][e,:,:,z][mask].max()))
            self.shared_peak=max(peak,1e-12)
            self.echo.clear()
            for i,te in enumerate(result["te_ms"]):self.echo.addItem(str(result["image_labels"][i]) if "image_labels" in result else f"TE {te:g} ms")
            self._sync_slice()
            self.result_coil.setRange(1,result["kspace"].shape[1])
            self.mag_window.setValue(100)
        finally:self._result_updating=False
        self.export_button.setEnabled(True); self.progress.setValue(100)
        self.process_button.setEnabled(json.loads(str(result["metadata"]))["protocol"]["family"]=="GRE" and len(result["te_ms"])>1)
        meta=json.loads(str(result["metadata"])); stats=meta["shim"]
        self.side_status.setText(f"Acquisition complete · {meta['engine']} · {meta['fft_backend']} · shim RMS {stats['pre_rms_hz']:.2f} → {stats['post_rms_hz']:.2f} Hz. Arbitrary signal units." + ("\nLarge B0 bin phase step; increase field bins for accuracy." if meta["max_bin_step_readout_phase_rad"]>.5 else "") + ("\nReadout interpolation bound is large; increase max readout nodes (or use Direct for GRE/SE)." if (meta.get("bloch") or {}).get("readout_interpolation_bound",0)>.02 else ""))
        self.visual.setCurrentIndex(1); self._draw_result()


    def _cancel_scan(self):
        if self.worker is not None:
            self.worker.requestInterruption(); self.cancel_scan_button.setEnabled(False)
            self.side_status.setText("Cancelling at next computation checkpoint…")

    def _scan_finished(self):
        worker=self.worker; self.worker=None; self.settings.setEnabled(True); self.sidebar.setEnabled(True)
        self.cancel_scan_button.hide();self._workflow_update()
        if worker:worker.deleteLater()

    def _plane(self):
        return PLANES[self.result_plane.currentText()]

    def _sync_slice(self):
        if self.result is None:return
        axis,_,_=self._plane()
        blocked=self.result_slice.blockSignals(True)
        self.result_slice.setRange(0,self.result["complex_image"].shape[axis+1]-1)
        self.result_slice.setValue(self.voxel[axis])
        self.result_slice.blockSignals(blocked)

    def _slice_changed(self,value):
        if self._result_updating or self.result is None:return
        axis,_,_=self._plane(); loc=list(self.voxel); loc[axis]=value
        self.voxel=tuple(loc); self._draw_result()

    def _plane_changed(self,*args):
        if self._result_updating:return
        self._sync_slice(); self._draw_result()

    def _set_result_mode(self,mode):
        self.result_mode=mode; self._result_press=None
        for key,b in self.result_buttons.items():b.setChecked(key==mode)
        self._draw_result()

    def _navigate_result(self,event,plane):
        if plane is None or event.xdata is None or event.ydata is None:return
        shape=self.result["complex_image"].shape[1:]
        loc=move_crosshair(self.voxel,shape,plane,event.xdata,event.ydata)
        if loc!=self.voxel:
            self.voxel=loc; self._sync_slice(); self._draw_result()

    def _result_click(self,event):
        if self.result is None or event.button!=1 or event.inaxes not in self.result_axes:return
        kind,plane=self.result_axes[event.inaxes]
        self._result_press=dict(axes=event.inaxes,kind=kind,plane=plane,x=event.x,y=event.y,drag=False)
        if self.result_mode=="magnitude" and plane is not None:
            name=next(k for k,p in PLANES.items() if p==plane)
            blocked=self.result_plane.blockSignals(True);self.result_plane.setCurrentText(name);self.result_plane.blockSignals(blocked)
            self._sync_slice()
        if self.result_mode!="overview":self._navigate_result(event,plane)

    def _result_motion(self,event):
        press=self._result_press
        if press is None or event.inaxes is not press["axes"]:return
        if not press["drag"] and is_drag(press["x"],press["y"],event.x,event.y):press["drag"]=True
        if press["drag"]:self._navigate_result(event,press["plane"])

    def _result_release(self,event):
        press=self._result_press; self._result_press=None
        if press is None or event.button!=1 or event.inaxes is not press["axes"]:return
        if press["drag"] or is_drag(press["x"],press["y"],event.x,event.y):
            self._navigate_result(event,press["plane"]);return
        self._navigate_result(event,press["plane"])
        if self.result_mode=="overview":self._set_result_mode(press["kind"])

    def _result_scroll(self,event):
        if self.result is None or event.inaxes not in self.result_axes:return
        kind,plane=self.result_axes[event.inaxes]
        if not event.step:return
        step=int(np.sign(event.step))*max(1,int(abs(event.step)))
        shape=self.result["complex_image"].shape[1:]
        if plane is not None:
            if self.result_mode=="magnitude":
                name=next(k for k,p in PLANES.items() if p==plane)
                blocked=self.result_plane.blockSignals(True);self.result_plane.setCurrentText(name);self.result_plane.blockSignals(blocked)
            self.voxel=step_slice(self.voxel,shape,plane,step);self._sync_slice()
        elif kind=="kspace":self.kspace_z=int(np.clip(self.kspace_z+step,0,shape[2]-1))
        else:return
        self._draw_result()

    def _result_spec(self,kind,plane=None):
        r=self.result; e=max(0,self.echo.currentIndex()); c=self.result_coil.value()-1
        idx=self.voxel; name=next((k for k,v in PLANES.items() if v==plane),"")
        def cut(a):return np.take(a,idx[plane[0]],axis=plane[0]).T
        if kind=="magnitude":
            return cut(r["magnitude"][e]),f"Magnitude · {name}","gray",0,self.shared_peak*self.mag_window.value()/100," a.u.",plane
        if kind=="phase":
            return cut(r["phase_rad"][e]),f"Phase · {name} (rad)","twilight",-np.pi,np.pi," rad",plane
        if kind=="kspace":
            filled=self.kspace_view.currentIndex()==1 and "reconstructed_kspace" in r
            raw=r["reconstructed_kspace" if filled else "kspace"][e,c]
            data=np.log1p(np.abs(raw[:,:,self.kspace_z])).T
            return data,f"{'GRAPPA-filled' if filled else 'Acquired'} log k-space · Rx {c+1} · kz {self.kspace_z}","gray",0,max(float(data.max()),1e-12),"",None
        map_name=self.result_map.currentText(); sens=r["receive_sensitivity"][c]
        if map_name=="CLEAR-SWI":
            data=cut(r["clearswi"]);title=map_name;cmap="gray";lo=0;hi=max(float(data.max()),1e-12);unit=" a.u."
        elif map_name=="QSM (ppm)":
            data=cut(r["qsm_ppm"]);title=map_name;cmap="coolwarm";hi=max(float(np.abs(data).max()),1e-6);lo=-hi;unit=" ppm"
        elif map_name=="MP2RAGE UNI":
            data=cut(r["mp2rage_uni"]);title="MP2RAGE signed UNI";cmap="gray";lo=-.5;hi=.5;unit=""
        elif map_name=="Rx magnitude":
            data=np.abs(cut(sens));title=f"Rx {c+1} sensitivity";cmap="viridis";lo=0;hi=max(1.,float(data.max()));unit=""
        elif map_name=="Rx phase":
            data=np.angle(cut(sens));title=f"Rx {c+1} phase (rad)";cmap="twilight";lo=-np.pi;hi=np.pi;unit=" rad"
        elif map_name.startswith("B0"):
            data=cut(r["b0_pre_hz" if map_name=="B0 before shim" else "b0_post_hz"])
            hi=max(float(np.max(np.abs(cut(r["b0_pre_hz"])))),float(np.max(np.abs(cut(r["b0_post_hz"])))),1e-6)
            title=map_name+" (Hz, common scale)";cmap="coolwarm";lo=-hi;unit=" Hz"
        elif map_name=="B1+ scale":
            data=cut(r["b1_scale_map"]);title="B1+ / nominal";cmap="viridis";lo=0;hi=max(1.,float(data.max()));unit=""
        elif map_name=="Relative PD proxy":
            data=cut(r["relative_pd_map"]);title=map_name;cmap="gray";lo=0;hi=1;unit=""
        elif map_name in ("T1 (ms)","T2 (ms)","T2* (ms)"):
            key={"T1 (ms)":"t1_map_s","T2 (ms)":"t2_map_s","T2* (ms)":"t2star_map_s"}[map_name]
            data=cut(r[key])*1000;title=map_name;cmap="viridis";lo=0;hi=max(1.,float(data.max()));unit=" ms"
        elif map_name=="Tissue labels":
            data=cut(r["tissue_labels"]);title=map_name;cmap="tab10";lo=0;hi=9;unit=""
        elif map_name=="Mixed tissue fraction":
            fr=np.stack([cut(a) for a in r["tissue_fractions"]]);data=1-np.maximum(fr.max(axis=0),1-fr.sum(axis=0))
            title="1 − dominant fraction (incl. air)";cmap="magma";lo=0;hi=1;unit=""
        else:
            key="acs_mask" if map_name=="ACS mask" else "acquired_mask"
            data=r[key][:,:,r[key].shape[-1]//2].T
            return data,"Central kz "+map_name,"gray",0,1,"",None
        return data,title+" · "+name,cmap,lo,hi,unit,plane

    def _draw_result(self,*args):
        if self._result_updating:return
        if self.result is None:
            if self._result_layout!="empty":
                self.result_fig.clear();self.result_axes={};self._result_artists=[];self._result_layout="empty"
                ax=self.result_fig.add_subplot(111);ax.set_facecolor(BG);ax.axis("off")
                ax.text(.5,.5,"No acquisition yet\nRun localizer, verify timing, then press SCAN.",color=FG,ha="center",va="center",transform=ax.transAxes)
            self.result_canvas.draw_idle();return
        plane=self._plane(); shape=self.result["complex_image"].shape[1:]
        if self.result_mode=="overview":
            panels=[("magnitude",plane),("phase",plane),("kspace",None),("map",plane)]; rows,cols=2,2
            hint="Click any panel to enlarge • drag spatial crosshair • scroll to change slice"
        elif self.result_mode=="magnitude":
            panels=[("magnitude",PLANES[n]) for n in ("Axial","Sagittal","Coronal")] if shape[2]>1 else [("magnitude",PLANES["Axial"])]
            rows,cols=1,len(panels)
            hint="Drag in any view to navigate the other planes • scroll to change the current plane • Overview to return"
            if shape[2]==1:hint="Single acquired slice: only axial anatomy available • Overview to return"
        else:
            panels=[(self.result_mode,None if self.result_mode=="kspace" else plane)]; rows,cols=1,1
            hint="Scroll to browse kz partitions • Overview to return" if self.result_mode=="kspace" else "Drag crosshair • scroll to change slice • choose plane above • Overview to return"
        if self.result_hint.text()!=hint:self.result_hint.setText(hint)
        specs=[self._result_spec(kind,p) for kind,p in panels]
        layout=(self.result_mode,rows,cols,tuple((kind,spec[-1],spec[0].shape) for (kind,_),spec in zip(panels,specs)))
        spacing=np.linalg.norm(self.result["affine_mm"][:3,:3],axis=0)
        if layout!=self._result_layout:
            self.result_fig.clear();self.result_axes={};self._result_artists=[];self._result_layout=layout
            axs=self.result_fig.subplots(rows,cols,squeeze=False).ravel()
            for a,(kind,_),spec in zip(axs,panels,specs):
                data,title,cmap,lo,hi,unit,p=spec
                style_axis(a,title); a.set_xticks([]);a.set_yticks([])
                aspect=float(spacing[p[2]]/spacing[p[1]]) if p is not None else "equal"
                image=a.imshow(data,origin="lower",cmap=cmap,vmin=lo,vmax=hi,interpolation="nearest",aspect=aspect)
                self.result_axes[a]=(kind,p)
                cross=None
                if p is not None:
                    _,u,v=p; x,y=self.voxel[u],self.voxel[v]
                    line_x=a.axvline(x,color=ACC,lw=.8);line_y=a.axhline(y,color=ACC,lw=.8)
                    label=a.annotate("",xy=(x,y),xytext=(8,8),textcoords="offset points",color="white",fontsize=9,
                        bbox=dict(boxstyle="round,pad=.25",fc="#111925",ec=ACC,alpha=.88),clip_on=True)
                    cross=(line_x,line_y,label)
                self._result_artists.append((a,image,cross))
        # Update existing artists instead of rebuilding axes during a drag.
        for (a,image,cross),spec in zip(self._result_artists,specs):
            data,title,cmap,lo,hi,unit,p=spec
            image.set_data(data);image.set_cmap(cmap);image.set_clim(lo,hi)
            if p is not None:
                axis,u,v=p; x,y=self.voxel[u],self.voxel[v]
                a.set_title(f"{title} · slice {self.voxel[axis]+1}/{shape[axis]}",color=FG,fontsize=9,loc="left")
                line_x,line_y,label=cross
                line_x.set_xdata([x,x]);line_y.set_ydata([y,y])
                label.xy=(x,y);right=x<data.shape[1]/2;upper=y<data.shape[0]/2
                label.set_position((8 if right else -8,8 if upper else -8))
                label.set_ha("left" if right else "right");label.set_va("bottom" if upper else "top")
                label.set_text(f"{float(data[y,x]):.5g}{unit}")
            else:a.set_title(title,color=FG,fontsize=9,loc="left")
        self.result_canvas.draw_idle()

    def _export(self):
        if self.result is None or self.worker is not None or self.export_worker is not None:return
        dialog=QtWidgets.QDialog(self); dialog.setWindowTitle("Select acquisition data to save"); dialog.resize(510,600)
        layout=QtWidgets.QVBoxLayout(dialog); layout.addWidget(QtWidgets.QLabel("Each checked product is exported separately. Metadata is always included."))
        checks={}
        container=QtWidgets.QWidget(); l=QtWidgets.QVBoxLayout(container)
        for key,label in PRODUCTS.items():
            if key in ("relative_pd_map","reconstructed_kspace","acs_mask","t1_map_s","t2_map_s","t2star_map_s","mp2rage_uni","clearswi","qsm_ppm") and key not in self.result:continue
            if key=="nifti_mp2rage_uni" and "mp2rage_uni" not in self.result:continue
            w=QtWidgets.QCheckBox(label); w.setChecked(key in ("kspace","receive_sensitivity","nifti_magnitude","nifti_phase"))
            checks[key]=w; l.addWidget(w)
        l.addStretch(); layout.addWidget(scroll(container))
        row=QtWidgets.QHBoxLayout(); layout.addLayout(row)
        button(row,"Select all",lambda: [w.setChecked(True) for w in checks.values()])
        button(row,"Clear all",lambda: [w.setChecked(False) for w in checks.values()])
        buttons=QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok|QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject);layout.addWidget(buttons)
        if dialog.exec()!=QtWidgets.QDialog.DialogCode.Accepted:return
        keys=[key for key,w in checks.items() if w.isChecked()]
        if not keys:return
        folder=QtWidgets.QFileDialog.getExistingDirectory(self,"Choose parent folder for acquisition export")
        if not folder:return
        self.sidebar.setEnabled(False); self.settings.setEnabled(False)
        self.side_status.setText("Exporting selected acquisition products…")
        self.export_worker=ExportThread(folder,self.result,keys,self)
        self.export_worker.completed.connect(lambda path:self.side_status.setText(f"Exported to:\n{path}"))
        self.export_worker.failed.connect(lambda msg:self._error("Export failed",msg))
        self.export_worker.finished.connect(self._export_finished)
        self.export_worker.start()

    def _export_finished(self):
        worker=self.export_worker; self.export_worker=None
        self.sidebar.setEnabled(True); self.settings.setEnabled(True)
        if worker:worker.deleteLater()

    def _error(self,title,exc):
        self.side_status.setText(f"{title}: {exc}")
        QtWidgets.QMessageBox.warning(self,title,str(exc))

    def closeEvent(self,event):
        if self.worker is not None or self.export_worker is not None:
            self.statusBar().showMessage("Wait for the current acquisition/export to finish."); event.ignore(); return
        self.comparison.clear();self.history.close();self.result=None
        self.plotter.close(); super().closeEvent(event)


def main():
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window=MainWindow(); window.show(); sys.exit(app.exec())
