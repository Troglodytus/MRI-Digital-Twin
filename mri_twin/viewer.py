"""Local Qt/VTK desktop geometry viewer. No signal simulation yet."""
import sys
import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from qtpy import QtCore, QtWidgets

from .geometry import Scanner
from .importers import load_mesh, load_nifti


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.scanner = Scanner()
        self.imported = None
        self.import_actor = None
        self.setWindowTitle("MRI Digital Twin | Geometry Studio")
        self.resize(1250, 820)
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        layout = QtWidgets.QHBoxLayout(root)
        panel = QtWidgets.QWidget()
        panel.setFixedWidth(290)
        controls = QtWidgets.QVBoxLayout(panel)
        layout.addWidget(panel)
        self.plotter = QtInteractor(root)
        layout.addWidget(self.plotter.interactor, 1)
        self.plotter.set_background("#111925", top="#26364a")
        self.plotter.add_axes()
        self._build_scene()

        title = QtWidgets.QLabel("<h2>MRI Digital Twin</h2><b>Geometry studio · v0.1</b>")
        controls.addWidget(title)
        s = self.scanner
        summary = QtWidgets.QLabel(
            f"B0: {s.b0_t:g} T (+z)\n"
            f"Larmor: {s.larmor_mhz:.3f} MHz\n"
            f"Bore diameter: {2*s.bore_radius_m*1000:.0f} mm\n"
            f"Water sphere: Ø {2*s.phantom.radius_m*1000:.0f} mm\n"
            f"Receive array: {s.receive.channels} channels\n"
            f"Ring diameter: {2*s.receive.ring_radius_m*1000:.0f} mm\n"
            f"Loop diameter: {2*s.receive.loop_radius_m*1000:.0f} mm")
        summary.setWordWrap(True)
        controls.addWidget(summary)

        group = QtWidgets.QGroupBox("Scene visibility")
        g = QtWidgets.QVBoxLayout(group)
        self.bore_check = self._check(g, "Scanner bore (schematic)", True, self._bore_visible)
        self.coil_check = self._check(g, "Receive loops", True, self._coils_visible)
        self.label_check = self._check(g, "Channel labels", False, self._labels_visible)
        self.phantom_check = self._check(g, "Phantom", True, self._phantom_visible)
        controls.addWidget(group)

        group = QtWidgets.QGroupBox("Receive channel")
        g = QtWidgets.QVBoxLayout(group)
        self.channel = QtWidgets.QComboBox()
        self.channel.addItem("All channels")
        for loop in s.receive.loops():
            self.channel.addItem(f"Channel {loop.channel:02d}")
        self.channel.currentIndexChanged.connect(self._select_channel)
        g.addWidget(self.channel)
        self.channel_info = QtWidgets.QLabel("16 tangential receive loops.")
        self.channel_info.setWordWrap(True)
        g.addWidget(self.channel_info)
        controls.addWidget(group)

        group = QtWidgets.QGroupBox("Phantom / model")
        g = QtWidgets.QVBoxLayout(group)
        for label, slot in [
            ("Import 3D mesh…", self._import_mesh),
            ("Import NIfTI volume…", self._import_nifti),
            ("Restore water sphere", self._restore_sphere),
        ]:
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(slot)
            g.addWidget(button)
        self.model_info = QtWidgets.QLabel("Water sphere at scanner isocentre.\nT1 = 3 s; T2 = 2 s (illustrative).")
        self.model_info.setWordWrap(True)
        g.addWidget(self.model_info)
        g.addWidget(QtWidgets.QLabel("Surface / volume opacity"))
        self.opacity = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.opacity.setRange(5, 100)
        self.opacity.setValue(45)
        self.opacity.valueChanged.connect(self._set_opacity)
        g.addWidget(self.opacity)
        controls.addWidget(group)

        group = QtWidgets.QGroupBox("Camera")
        g = QtWidgets.QVBoxLayout(group)
        for label, slot in [
            ("Perspective / reset", self._reset_camera),
            ("Axial (XY)", lambda: self.plotter.view_xy()),
            ("Coronal (XZ)", lambda: self.plotter.view_xz()),
            ("Sagittal (YZ)", lambda: self.plotter.view_yz()),
        ]:
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(slot)
            g.addWidget(button)
        controls.addWidget(group)
        controls.addStretch()
        note = QtWidgets.QLabel("Coordinates: mm. Geometry only — no computed B1, B0 perturbations or MRI signals.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #687485;")
        controls.addWidget(note)
        self.statusBar().showMessage("Left drag: rotate | scroll: zoom | middle drag: pan")
        self._reset_camera()

    @staticmethod
    def _check(layout, label, checked, slot):
        box = QtWidgets.QCheckBox(label)
        box.setChecked(checked)
        box.toggled.connect(slot)
        layout.addWidget(box)
        return box

    def _build_scene(self):
        p, s = self.plotter, self.scanner
        bore = pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1),
                           radius=s.bore_radius_m*1000, height=s.display_bore_length_m*1000,
                           resolution=120, capping=False)
        self.bore_actor = p.add_mesh(bore, color="#a6b8ce", opacity=0.10,
                                     smooth_shading=True, name="bore")
        # A visible outline marks the two ends of the schematic bore.
        self.bore_edges = []
        for z in (-s.display_bore_length_m*500, s.display_bore_length_m*500):
            t = np.linspace(0, 2*np.pi, 129)
            r = s.bore_radius_m*1000
            points = np.column_stack((r*np.cos(t), r*np.sin(t), np.full_like(t, z)))
            self.bore_edges.append(p.add_mesh(pv.lines_from_points(points),
                                             color="#8699ad", opacity=.4, line_width=2))
        sphere = pv.Sphere(radius=s.phantom.radius_m*1000,
                           center=np.asarray(s.phantom.center_m)*1000,
                           theta_resolution=72, phi_resolution=72)
        self.sphere_actor = p.add_mesh(sphere, color="#42b9e8", opacity=.45,
                                       smooth_shading=True, name="water_sphere")
        self.coil_actors = []
        for loop in s.receive.loops():
            path = pv.lines_from_points(loop.points_m()*1000)
            tube = path.tube(radius=1.2, n_sides=10)
            self.coil_actors.append(p.add_mesh(tube, color="#d99348",
                smooth_shading=True, name=f"rx_{loop.channel:02d}"))
        labels = np.asarray([loop.center_m for loop in s.receive.loops()])*1000
        labels[:, :2] *= 1.10
        self.labels = p.add_point_labels(labels, [f"{i+1:02d}" for i in range(len(labels))],
            font_size=12, text_color="white", shape_opacity=.4,
            show_points=False, always_visible=True, name="channel_labels")
        self.labels.SetVisibility(False)
        arrow = pv.Arrow(start=(-170, 0, -55), direction=(0, 0, 1), scale=110)
        p.add_mesh(arrow, color="#a4e7a1", name="b0_direction")
        p.add_point_labels([[-170, 0, 70]], ["B0 +z"], font_size=14,
                           text_color="white", show_points=False, shape_opacity=0)
        p.add_text("SCANNER ISOCENTRE  |  GEOMETRY ONLY", position="upper_left",
                   font_size=10, color="white")

    def _reset_camera(self):
        self.plotter.camera_position = [(420, -550, 350), (0, 0, 0), (0, 0, 1)]
        self.plotter.render()

    def _bore_visible(self, checked):
        for actor in [self.bore_actor, *self.bore_edges]:
            actor.SetVisibility(checked)
        self.plotter.render()

    def _coils_visible(self, checked):
        for actor in self.coil_actors:
            actor.SetVisibility(checked)
        self.plotter.render()

    def _labels_visible(self, checked):
        self.labels.SetVisibility(checked)
        self.plotter.render()

    def _phantom_visible(self, checked):
        self.sphere_actor.SetVisibility(checked and self.imported is None)
        if self.import_actor is not None:
            self.import_actor.SetVisibility(checked)
        self.plotter.render()

    def _select_channel(self, index):
        for i, actor in enumerate(self.coil_actors):
            actor.GetProperty().SetColor(*( (1., .85, .3) if index == i+1 else (.85, .57, .28) ))
            actor.GetProperty().SetOpacity(1. if index in (0, i+1) else .25)
        if index:
            loop = self.scanner.receive.loops()[index-1]
            xyz = np.asarray(loop.center_m)*1000
            self.channel_info.setText(f"Ch {index:02d} | centre: ({xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f}) mm")
        else:
            self.channel_info.setText("16 tangential receive loops.")
        self.plotter.render()

    def _set_opacity(self, value):
        alpha = value / 100
        self.sphere_actor.GetProperty().SetOpacity(alpha)
        if self.import_actor is not None:
            if self.imported.kind == "mesh":
                self.import_actor.GetProperty().SetOpacity(alpha)
            else:
                self._volume_opacity(self.import_actor, self.imported.clim, alpha)
        self.plotter.render()

    @staticmethod
    def _volume_opacity(actor, clim, alpha):
        # Explicit scalar opacity transfer function; no intensity normalization of stored data.
        lo, hi = clim
        transfer = actor.GetProperty().GetScalarOpacity()
        transfer.RemoveAllPoints()
        transfer.AddPoint(lo, 0.)
        transfer.AddPoint(lo + .1*(hi-lo), 0.)
        transfer.AddPoint(lo + .5*(hi-lo), .18*alpha)
        transfer.AddPoint(hi, .75*alpha)
        transfer.Modified()

    def _import_mesh(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load mesh", "",
            "Meshes (*.stl *.obj *.ply *.vtp *.vtk)")
        if not path:
            return
        unit, accepted = QtWidgets.QInputDialog.getItem(self, "Mesh units",
            "Source coordinate units:", ["mm", "cm", "m"], 0, False)
        if accepted:
            self._load(lambda: load_mesh(path, unit))

    def _import_nifti(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load NIfTI", "",
            "NIfTI volumes (*.nii *.nii.gz)")
        if path:
            self._load(lambda: load_nifti(path))

    def _load(self, loader):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            model = loader()
            alpha = self.opacity.value()/100
            if model.kind == "mesh":
                actor = self.plotter.add_mesh(model.dataset, color="#55c8ef",
                    smooth_shading=True, opacity=alpha, reset_camera=False, render=False)
            else:
                actor = self.plotter.add_volume(model.dataset, scalars="intensity",
                    cmap="gray", clim=model.clim, opacity="linear", shade=False,
                    show_scalar_bar=False, reset_camera=False, render=False)
                self._volume_opacity(actor, model.clim, alpha)
            if self.import_actor is not None and self.import_actor is not actor:
                self.plotter.remove_actor(self.import_actor, reset_camera=False, render=False)
            self.imported, self.import_actor = model, actor
            self.phantom_check.setChecked(True)
            self._phantom_visible(True)
            bounds = np.asarray(model.dataset.bounds).reshape(3, 2)
            extent = bounds[:, 1] - bounds[:, 0]
            text = f"{model.name}\n{model.description}\nExtent: {extent[0]:.1f} × {extent[1]:.1f} × {extent[2]:.1f} mm"
            if np.hypot(*np.max(np.abs(bounds[:2]), axis=1)) > self.scanner.receive.ring_radius_m*1000:
                text += "\nCheck clearance: model bounding box may extend beyond the coil ring."
            self.model_info.setText(text)
            self.statusBar().showMessage("Model loaded locally; no material properties inferred.")
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Import failed", str(exc))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _restore_sphere(self):
        if self.import_actor is not None:
            self.plotter.remove_actor(self.import_actor, reset_camera=False)
        self.imported = self.import_actor = None
        self.phantom_check.setChecked(True)
        self._phantom_visible(True)
        self.model_info.setText("Water sphere at scanner isocentre.\nT1 = 3 s; T2 = 2 s (illustrative).")
        self.statusBar().showMessage("Default water sphere restored.")

    def closeEvent(self, event):
        self.plotter.close()
        super().closeEvent(event)


def main():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
