"""Napari widget for inspecting and editing neuron segmentations.

This module provides :class:`NeuronSegmentationWidget`, a Qt widget that
is designed to work with :class:`NeuronHyperstack` from
``neuron_hyperstack.py``.

Two usage patterns are supported:

1. Let the widget create the :class:`NeuronHyperstack` instance::

       viewer = napari.Viewer()
       w = NeuronSegmentationWidget(viewer)
       viewer.window.add_dock_widget(w, area="right")
       # then, from the widget GUI, choose a .tif (recording)
       # or .h5 (results file). The widget constructs NeuronHyperstack
       # in the background.

2. Provide an existing :class:`NeuronHyperstack` instance::

       hs = NeuronHyperstack.from_recording("movie.tif", scaling=(fps, dz, dx, dy))
       viewer = napari.Viewer()
       w = NeuronSegmentationWidget(viewer, hs)
       viewer.window.add_dock_widget(w, area="right")

In both cases, the widget pre-fills its GUI with information from the
``NeuronHyperstack`` (recording path, results `.h5` path, scaling).

Whenever the segmentation for a layer is modified (via napari painting,
eraser, or the widget's own label tools), the widget calls
``NeuronHyperstack._save_layer_dataset("segmentation", ...)`` so that the
HDF5 file is kept up-to-date.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np

from .hyperstack import NeuronHyperstack

try:  # napari + Qt
    import napari
    from qtpy.QtCore import Qt
    from qtpy.QtGui import QKeySequence
    from qtpy.QtWidgets import (
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMessageBox,
        QPushButton,
        QSlider,
        QSpinBox,
        QVBoxLayout,
        QWidget,
        QShortcut,
    )
except ImportError:  # pragma: no cover - only needed when used inside napari
    napari = None  # type: ignore
    QWidget = object  # type: ignore

try:  # optional matplotlib import for activity viewer
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
except ImportError:  # pragma: no cover - activity viewer will be disabled
    FigureCanvas = None  # type: ignore
    Figure = None  # type: ignore


class NeuronSegmentationWidget(QWidget):
    """Napari widget to visualise and edit neuron segmentations.

    Parameters
    ----------
    viewer:
        The napari viewer instance.
    hyperstack:
        Optional :class:`NeuronHyperstack` instance. If ``None``, the
        widget starts in an uninitialised state and the user chooses a
        recording/results file from the GUI.
    """

    def __init__(
        self,
        viewer: "napari.Viewer",  # type: ignore[name-defined]
        hyperstack: Optional[NeuronHyperstack] = None,
    ) -> None:
        if napari is None:  # pragma: no cover
            raise RuntimeError("napari and qtpy are required to use this widget.")

        super().__init__()

        self.viewer = viewer
        self.hs: Optional[NeuronHyperstack] = None

        # references to viewer layers so we can update them instead of
        # adding new ones every time
        self._raw_layer = None
        self._mean_layer = None
        self._max_layer = None
        self._corr_layer = None
        self._mask_layer = None
        self._seg_layer = None

        # activity viewer dock & widget
        self._activity_widget = None
        self._activity_dock = None

        self._build_ui()

        if hyperstack is not None:
            self.attach_hyperstack(hyperstack)

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        layout = QVBoxLayout()
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # === Section 1: file & metadata =================================
        file_group = QGroupBox("Input data", self)
        file_layout = QVBoxLayout()
        file_layout.setContentsMargins(6, 6, 6, 6)
        file_layout.setSpacing(4)

        # User input: path to recording (.tif) or results (.h5)
        in_row = QHBoxLayout()
        self.input_path_edit = QLineEdit(self)
        self.input_path_edit.setPlaceholderText("Recording .tif or results .h5")

        browse_btn = QPushButton("Browse…", self)
        browse_btn.clicked.connect(self._on_browse)

        load_btn = QPushButton("Load", self)
        load_btn.clicked.connect(self._on_load_clicked)

        in_row.addWidget(self.input_path_edit, stretch=1)
        in_row.addWidget(browse_btn)
        in_row.addWidget(load_btn)
        file_layout.addLayout(in_row)

        # Recording & results paths (read-only info)
        info_form = QFormLayout()
        info_form.setContentsMargins(0, 0, 0, 0)
        info_form.setSpacing(2)

        self.recording_path_edit = QLineEdit(self)
        self.recording_path_edit.setReadOnly(True)

        self.results_path_edit = QLineEdit(self)
        self.results_path_edit.setReadOnly(True)

        info_form.addRow("Recording:", self.recording_path_edit)
        info_form.addRow("Results (.h5):", self.results_path_edit)

        file_layout.addLayout(info_form)

        # scaling (display only, values come from NeuronHyperstack)
        scale_form = QFormLayout()
        scale_form.setContentsMargins(0, 0, 0, 0)
        scale_form.setSpacing(2)

        self.fps_spin = QDoubleSpinBox(self)
        self.fps_spin.setRange(0.001, 1_000_000.0)
        self.fps_spin.setDecimals(3)
        self.fps_spin.setEnabled(False)

        self.z_scale_spin = QDoubleSpinBox(self)
        self.z_scale_spin.setRange(0.0, 1_000_000.0)
        self.z_scale_spin.setDecimals(3)
        self.z_scale_spin.setEnabled(False)

        self.x_scale_spin = QDoubleSpinBox(self)
        self.x_scale_spin.setRange(0.0, 1_000_000.0)
        self.x_scale_spin.setDecimals(3)
        self.x_scale_spin.setEnabled(False)

        self.y_scale_spin = QDoubleSpinBox(self)
        self.y_scale_spin.setRange(0.0, 1_000_000.0)
        self.y_scale_spin.setDecimals(3)
        self.y_scale_spin.setEnabled(False)

        scale_form.addRow("Frames / s:", self.fps_spin)
        scale_form.addRow("μm / pixel (Z):", self.z_scale_spin)
        scale_form.addRow("μm / pixel (X):", self.x_scale_spin)
        scale_form.addRow("μm / pixel (Y):", self.y_scale_spin)

        file_layout.addLayout(scale_form)

        file_group.setLayout(file_layout)
        layout.addWidget(file_group)

        # === Section 2: Z selection =====================================
        z_group = QGroupBox("Z layer", self)
        z_layout = QVBoxLayout()
        z_layout.setContentsMargins(6, 6, 6, 6)
        z_layout.setSpacing(4)

        z_row = QHBoxLayout()
        z_label = QLabel("Z index:", self)
        self.z_spin = QSpinBox(self)
        self.z_spin.setRange(0, 0)
        self.z_spin.setValue(0)
        self.z_spin.setEnabled(False)
        self.z_spin.valueChanged.connect(self._on_z_changed)
        z_row.addWidget(z_label)
        z_row.addWidget(self.z_spin)
        z_layout.addLayout(z_row)

        # self.z_slider = QSlider(Qt.Horizontal, self)
        # self.z_slider.setRange(0, 0)
        # self.z_slider.setValue(0)
        # self.z_slider.setEnabled(False)
        # self.z_slider.valueChanged.connect(self.z_spin.setValue)
        # z_layout.addWidget(self.z_slider)

        z_group.setLayout(z_layout)
        layout.addWidget(z_group)

        # === Section 3: projections & correlation =======================
        proj_group = QGroupBox("Projections & correlation", self)
        proj_layout = QHBoxLayout()
        proj_layout.setContentsMargins(6, 6, 6, 6)
        proj_layout.setSpacing(4)

        self.show_raw_btn = QPushButton("Show raw", self)
        self.show_raw_btn.setEnabled(False)
        self.show_raw_btn.clicked.connect(self._update_raw_layer)

        self.show_mean_btn = QPushButton("Show mean", self)
        self.show_mean_btn.setEnabled(False)
        self.show_mean_btn.clicked.connect(self._on_show_mean)

        self.show_max_btn = QPushButton("Show max", self)
        self.show_max_btn.setEnabled(False)
        self.show_max_btn.clicked.connect(self._on_show_max)

        self.show_corr_btn = QPushButton("Local correlation", self)
        self.show_corr_btn.setEnabled(False)
        self.show_corr_btn.clicked.connect(self._on_show_corr)

        proj_layout.addWidget(self.show_raw_btn)
        proj_layout.addWidget(self.show_mean_btn)
        proj_layout.addWidget(self.show_max_btn)
        proj_layout.addWidget(self.show_corr_btn)

        proj_group.setLayout(proj_layout)
        layout.addWidget(proj_group)

        # === Section 4: segmentation pre-compute ========================
        seg_group = QGroupBox("Segmentation pre-compute", self)
        seg_layout = QVBoxLayout()
        seg_layout.setContentsMargins(6, 6, 6, 6)
        seg_layout.setSpacing(4)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(4)

        # neighbor mode
        self.neighbor_mode_combo = QComboBox(self)
        self.neighbor_mode_combo.addItems(["4", "8"])
        self.neighbor_mode_combo.setCurrentText("8")
        self.neighbor_mode_combo.setEnabled(False)
        form.addRow("Neighbor mode:", self.neighbor_mode_combo)

        # min diameter (micron)
        self.min_diam_spin = QDoubleSpinBox(self)
        self.min_diam_spin.setRange(0.1, 1_000.0)
        self.min_diam_spin.setDecimals(2)
        self.min_diam_spin.setValue(3.0)
        self.min_diam_spin.setEnabled(False)
        form.addRow("Min diameter (μm):", self.min_diam_spin)

        # threshold (manual vs automatic)
        thresh_row = QHBoxLayout()
        self.threshold_spin = QDoubleSpinBox(self)
        self.threshold_spin.setDecimals(3)
        self.threshold_spin.setRange(-1.0, 1.0)
        self.threshold_spin.setSingleStep(0.01)
        self.threshold_spin.setValue(0.0)
        self.threshold_spin.setEnabled(False)

        self.auto_thresh_cb = QCheckBox("auto (local)", self)
        self.auto_thresh_cb.setChecked(True)
        self.auto_thresh_cb.setEnabled(False)
        self.auto_thresh_cb.toggled.connect(self._on_auto_thresh_toggled)

        thresh_row.addWidget(self.threshold_spin)
        thresh_row.addWidget(self.auto_thresh_cb)
        form.addRow("Corr threshold:", thresh_row)

        # footprint size (pixels)
        self.footprint_spin = QSpinBox(self)
        self.footprint_spin.setRange(1, 99)
        self.footprint_spin.setSingleStep(1)
        self.footprint_spin.setValue(4)
        self.footprint_spin.setEnabled(False)
        form.addRow("Footprint (px):", self.footprint_spin)

        seg_layout.addLayout(form)

        btn_row = QHBoxLayout()
        self.preview_btn = QPushButton("Preview mask", self)
        self.preview_btn.setEnabled(False)
        self.preview_btn.clicked.connect(self._on_preview)

        self.presegment_btn = QPushButton("Pre-segmentation", self)
        self.presegment_btn.setEnabled(False)
        self.presegment_btn.clicked.connect(self._on_presegment)

        btn_row.addWidget(self.preview_btn)
        btn_row.addWidget(self.presegment_btn)
        seg_layout.addLayout(btn_row)

        seg_group.setLayout(seg_layout)
        layout.addWidget(seg_group)

        # === Section 5: label tools =====================================
        label_group = QGroupBox("Label tools", self)
        label_layout = QHBoxLayout()
        label_layout.setContentsMargins(6, 6, 6, 6)
        label_layout.setSpacing(4)

        self.delete_label_btn = QPushButton("Delete", self)
        self.delete_label_btn.setEnabled(False)
        self.delete_label_btn.setToolTip("Delete selected label (DEL)")
        self.delete_label_btn.clicked.connect(self._on_delete_label)

        self.split_label_btn = QPushButton("Split", self)
        self.split_label_btn.setEnabled(False)
        self.split_label_btn.setToolTip("Split selected label (CTRL+SHIFT+S)")
        self.split_label_btn.clicked.connect(self._on_split_label)

        self.add_label_btn = QPushButton("Add", self)
        self.add_label_btn.setEnabled(False)
        self.add_label_btn.setToolTip("Add new label (INSERT)")
        self.add_label_btn.clicked.connect(self._on_add_label)

        self.reindex_labels_btn = QPushButton("Reindex", self)
        self.reindex_labels_btn.setEnabled(False)
        self.reindex_labels_btn.setToolTip("Re-index all label ids")
        self.reindex_labels_btn.clicked.connect(self._on_reindex_labels)

        self.activity_btn = QPushButton("Activity viewer", self)
        self.activity_btn.setEnabled(False)
        self.activity_btn.setCheckable(True)
        self.activity_btn.toggled.connect(self._on_toggle_activity)

        label_layout.addWidget(self.delete_label_btn)
        label_layout.addWidget(self.split_label_btn)
        label_layout.addWidget(self.add_label_btn)
        label_layout.addWidget(self.reindex_labels_btn)
        label_layout.addWidget(self.activity_btn)

        label_group.setLayout(label_layout)
        layout.addWidget(label_group)

        self.setLayout(layout)

        # install keyboard shortcuts for label tools
        self._setup_shortcuts()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def attach_hyperstack(self, hs: NeuronHyperstack) -> None:
        """Attach an existing :class:`NeuronHyperstack` and populate the GUI."""

        self.hs = hs

        # paths
        self.recording_path_edit.setText(str(hs.recording_path))
        if hs.results_path is not None:
            self.results_path_edit.setText(str(hs.results_path))
        else:
            self.results_path_edit.clear()

        # scaling (read-only display)
        fps, dz, dx, dy = hs.scaling
        self.fps_spin.setValue(float(fps))
        self.z_scale_spin.setValue(float(dz))
        self.x_scale_spin.setValue(float(dx))
        self.y_scale_spin.setValue(float(dy))

        # Z widgets
        self.z_spin.setEnabled(True)
        # self.z_slider.setEnabled(True)
        self.z_spin.setRange(0, hs.n_z - 1)
        # self.z_slider.setRange(0, hs.n_z - 1)
        self.z_spin.setValue(hs.current_z)
        # self.z_slider.setValue(hs.current_z)

        # enable controls that depend on data
        self.show_raw_btn.setEnabled(True)
        self.show_mean_btn.setEnabled(True)
        self.show_max_btn.setEnabled(True)
        self.show_corr_btn.setEnabled(True)

        self.neighbor_mode_combo.setEnabled(True)
        self.min_diam_spin.setEnabled(True)
        self.footprint_spin.setEnabled(True)
        self.auto_thresh_cb.setEnabled(True)
        self.threshold_spin.setEnabled(not self.auto_thresh_cb.isChecked())

        self.preview_btn.setEnabled(True)
        self.presegment_btn.setEnabled(True)

        # show initial raw layer
        self._update_raw_layer()

        # if a segmentation already exists for current Z, show it
        self._load_segmentation_for_current_z()

    # ------------------------------------------------------------------
    # Callbacks: file & Z
    # ------------------------------------------------------------------
    def _on_browse(self) -> None:
        """Open a file dialog to choose a recording (.tif) or results (.h5)."""

        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select recording or results",
            "",
            "Recordings (*.tif *.tiff);;Results (*.h5 *.hdf5);;All files (*)",
        )
        if filename:
            self.input_path_edit.setText(filename)

    def _on_load_clicked(self) -> None:
        """Create / load a :class:`NeuronHyperstack` from the chosen path."""

        path_str = self.input_path_edit.text().strip()
        if not path_str:
            return

        path = Path(path_str)
        if not path.exists():
            QMessageBox.warning(self, "File not found", f"Could not find: {path}")
            return

        suffix = path.suffix.lower()

        try:
            if suffix in {".tif", ".tiff"}:
                # use current scaling spins (even though they are disabled by default)
                scaling = (
                    float(self.fps_spin.value()) or 1.0,
                    float(self.z_scale_spin.value()) or 1.0,
                    float(self.x_scale_spin.value()) or 1.0,
                    float(self.y_scale_spin.value()) or 1.0,
                )
                hs = NeuronHyperstack.from_recording(path, scaling=scaling, overwrite=False)
            elif suffix in {".h5", ".hdf5"}:
                hs = NeuronHyperstack.from_results(path, overwrite=False)
            else:
                QMessageBox.warning(
                    self,
                    "Unsupported file",
                    "Please choose a .tif/.tiff recording or a .h5 results file.",
                )
                return
        except Exception as e:  # pragma: no cover - safety net
            QMessageBox.critical(self, "Error", f"Failed to load data:\n{e}")
            return

        self.attach_hyperstack(hs)

    def _on_z_changed(self, value: int) -> None:
        if self.hs is None:
            return
        self.hs.set_z_layer(int(value))
        # self.z_slider.blockSignals(True)
        # self.z_slider.setValue(int(value))
        # self.z_slider.blockSignals(False)

        self._update_raw_layer()
        self._load_segmentation_for_current_z()

        # update activity viewer if present
        if getattr(self, "_activity_widget", None) is not None:
            try:
                self._activity_widget.update_activity()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Projections & correlation
    # ------------------------------------------------------------------
    def _update_raw_layer(self) -> None:
        if self.hs is None:
            return
        data = self.hs.get_layer()  # (T, X, Y)
        # (Re-)create the layer if it was removed from the viewer
        if self._raw_layer is None or self._raw_layer not in self.viewer.layers:
            self._raw_layer = self.viewer.add_image(
                data,
                name=f"raw_z{self.hs.current_z}",
                colormap="gray",
                scale=self.hs.scale_txy,
                contrast_limits=np.quantile(data, [0.08,0.99999])
            )
        else:
            self._raw_layer.data = data
            self._raw_layer.name = f"raw_z{self.hs.current_z}"
            self._raw_layer.scale = self.hs.scale_txy

    def _on_show_mean(self) -> None:
        if self.hs is None:
            return
        proj = self.hs.mean_projection()
        if self._mean_layer is None or self._mean_layer not in self.viewer.layers:
            self._mean_layer = self.viewer.add_image(
                proj,
                name=f"mean_z{self.hs.current_z}",
                colormap="gray",
                scale=self.hs.scale_xy,
            )
        else:
            self._mean_layer.data = proj
            self._mean_layer.name = f"mean_z{self.hs.current_z}"
            self._mean_layer.scale = self.hs.scale_xy

    def _on_show_max(self) -> None:
        if self.hs is None:
            return
        proj = self.hs.max_projection()
        if self._max_layer is None or self._max_layer not in self.viewer.layers:
            self._max_layer = self.viewer.add_image(
                proj,
                name=f"max_z{self.hs.current_z}",
                colormap="gray",
                scale=self.hs.scale_xy,
            )
        else:
            self._max_layer.data = proj
            self._max_layer.name = f"max_z{self.hs.current_z}"
            self._max_layer.scale = self.hs.scale_xy

    def _on_show_corr(self) -> None:
        if self.hs is None:
            return
        neighbor_mode = self.neighbor_mode_combo.currentText()
        corr_map = self.hs.local_correlation_map(neighbor_mode=neighbor_mode, use_cache=True)
        if self._corr_layer is None or self._corr_layer not in self.viewer.layers:
            self._corr_layer = self.viewer.add_image(
                corr_map,
                name=f"corr_z{self.hs.current_z}",
                colormap="magma",
                scale=self.hs.scale_xy,
            )
        else:
            self._corr_layer.data = corr_map
            self._corr_layer.name = f"corr_z{self.hs.current_z}"
            self._corr_layer.scale = self.hs.scale_xy

    # ------------------------------------------------------------------
    # Segmentation pre-compute
    # ------------------------------------------------------------------
    def _on_auto_thresh_toggled(self, checked: bool) -> None:
        self.threshold_spin.setEnabled(not checked)

    def _on_preview(self) -> None:
        if self.hs is None:
            return

        z = self.hs.current_z
        
        neighbor_mode = self.neighbor_mode_combo.currentText()
        if self.auto_thresh_cb.isChecked():
            threshold = None
        else:
            threshold = float(self.threshold_spin.value())
        min_diam = float(self.min_diam_spin.value())

        mask = self.hs._segmentation_mask(z, threshold, min_diam, neighbor_mode)
        mask_labels = mask.astype(np.uint8, copy=False)

        if self._mask_layer is None or self._mask_layer not in self.viewer.layers:
            self._mask_layer = self.viewer.add_labels(
                mask_labels,
                name=f"mask_z{z}",
                scale=self.hs.scale_xy,
            )
        else:
            self._mask_layer.data = mask_labels
            self._mask_layer.name = f"mask_z{z}"
            self._mask_layer.scale = self.hs.scale_xy

    def _segmentation_exists_for_current_z(self) -> bool:
        """Return True if a non-empty segmentation exists in the HDF5 for current Z."""

        if self.hs is None or self.hs.results_path is None:
            return False
        arr = self.hs._load_layer_dataset("segmentation", self.hs.current_z)
        if arr is None:
            return False
        # consider it "existing" only if there is at least one non-zero label
        return bool(np.any(arr != 0))

    def _on_presegment(self) -> None:
        if self.hs is None:
            return

        z = self.hs.current_z

        # check if a segmentation already exists and confirm overwrite
        if self._segmentation_exists_for_current_z():
            reply = QMessageBox.question(
                self,
                "Overwrite segmentation?",
                f"A segmentation already exists for Z={z}.\n"
                "Do you want to overwrite it?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        neighbor_mode = self.neighbor_mode_combo.currentText()
        min_diam = float(self.min_diam_spin.value())
        footprint_size = int(self.footprint_spin.value())

        if self.auto_thresh_cb.isChecked():
            threshold = None
        else:
            threshold = float(self.threshold_spin.value())

        seg = self.hs.precompute_segmentation(
            z_index=z,
            threshold=threshold,
            min_diam=min_diam,
            footprint_size=footprint_size,
            neighbor_mode=neighbor_mode,
            use_cache=False,
        )

        # correlation map layer (for context)
        corr_map = self.hs.local_correlation_map(
            z_index=z,
            neighbor_mode=neighbor_mode,
            use_cache=True,
        )
        if self._corr_layer is None or self._corr_layer not in self.viewer.layers:
            self._corr_layer = self.viewer.add_image(
                corr_map,
                name=f"corr_z{z}",
                colormap="magma",
                scale=self.hs.scale_xy,
            )
        else:
            self._corr_layer.data = corr_map
            self._corr_layer.name = f"corr_z{z}"
            self._corr_layer.scale = self.hs.scale_xy

        # segmentation layer
        self._set_segmentation_layer(seg)


    def _load_segmentation_for_current_z(self) -> None:
        if self.hs is None:
            return
        if self.hs.results_path is None:
            return
        arr = self.hs._load_layer_dataset("segmentation", self.hs.current_z)
        if arr is None:
            return
        self._set_segmentation_layer(arr.astype(np.uint16, copy=False))

    def _set_segmentation_layer(self, data: np.ndarray) -> None:
        """Create or update the segmentation labels layer and hook events.

        Also wires up a callback so that *any* modification of the
        segmentation (painting, erasing, programmatic edits) is written
        back to the HDF5 file via ``_save_layer_dataset``.
        """

        if self.hs is None:
            return

        creating = False
        if self._seg_layer is None or self._seg_layer not in self.viewer.layers:
            creating = True
            self._seg_layer = self.viewer.add_labels(
                data,
                name=f"seg_z{self.hs.current_z}",
                scale=self.hs.scale_xy,
            )
            self._seg_layer.contour = 2
            # ensure only the selected label can be modified when painting
            try:
                self._seg_layer.preserve_labels = True
            except Exception:
                pass
        else:
            self._seg_layer.data = data
            self._seg_layer.name = f"seg_z{self.hs.current_z}"
            self._seg_layer.scale = self.hs.scale_xy

        # save when data is changed programmatically (e.g. delete/split/reindex)
        if creating:
            try:
                self._seg_layer.events.data.connect(self._on_segmentation_edited)
            except Exception:
                pass
    
            # also save when user paints/erases (mouse drag)
            try:
                if not hasattr(self, "_seg_drag_callback") or self._seg_drag_callback is None:
                    def _seg_drag_cb(layer, event):
                        """
                        Update HDF5 after paint/erase strokes.
    
                        This follows napari's mouse_drag_callbacks generator pattern.
                        """
                        # Only react in edit modes (paint/erase/fill)
                        edit_modes = {"paint", "erase", "fill"}
                        if hasattr(layer, "mode") and layer.mode not in edit_modes:
                            yield
                            return
    
                        # initial press
                        yield
    
                        # mouse move loop
                        while event.type == "mouse_move":
                            # (optional) we could throttle live updates here
                            yield
    
                        # mouse release: final save
                        self._save_current_segmentation_to_hdf5()
    
                    self._seg_drag_callback = _seg_drag_cb
                    self._seg_layer.mouse_drag_callbacks.append(_seg_drag_cb)
            except Exception:
                pass

        # initial save to HDF5
        self._save_current_segmentation_to_hdf5()

        # enable label tools now that a segmentation exists
        self.delete_label_btn.setEnabled(True)
        self.split_label_btn.setEnabled(True)
        self.add_label_btn.setEnabled(True)
        self.reindex_labels_btn.setEnabled(True)
        self.activity_btn.setEnabled(True)

    def _save_current_segmentation_to_hdf5(self) -> None:
        if self.hs is None or self.hs.results_path is None:
            return
        if self._seg_layer is None:
            return
        data = np.asarray(self._seg_layer.data, dtype=np.uint16)
        self.hs._save_layer_dataset("segmentation", data, z_index=self.hs.current_z)

    def _on_segmentation_edited(self, event=None) -> None:  # pragma: no cover - GUI callback
        self._save_current_segmentation_to_hdf5()

    # ------------------------------------------------------------------
    # Label tools
    # ------------------------------------------------------------------
    def _get_next_label_id(self) -> int:
        if self._seg_layer is None:
            return 1
        data = np.asarray(self._seg_layer.data)
        if data.size == 0:
            return 1
        used = np.unique(data)
        used = used[used > 0]
        if used.size == 0:
            return 1
        max_used = int(used.max())
        presence = np.zeros(max_used + 2, dtype=bool)
        presence[used.astype(int)] = True
        for candidate in range(1, max_used + 2):
            if not presence[candidate]:
                return candidate
        return min(max_used + 1, np.iinfo(np.uint16).max)

    def _on_delete_label(self) -> None:
        if self._seg_layer is None or self._seg_layer not in self.viewer.layers:
            QMessageBox.information(self, "No segmentation", "No segmentation layer available.")
            return

        sel = getattr(self._seg_layer, "selected_label", None)
        if sel is None or sel <= 0:
            return

        data = np.asarray(self._seg_layer.data, dtype=np.uint16)
        mask = data == sel
        if not np.any(mask):
            return

        data[mask] = 0
        self._seg_layer.data = data
        self._seg_layer.selected_label = 0

    def _on_split_label(self) -> None:
        if self._seg_layer is None or self._seg_layer not in self.viewer.layers:
            QMessageBox.information(self, "No segmentation", "No segmentation layer available.")
            return

        sel = getattr(self._seg_layer, "selected_label", None)
        if sel is None or sel <= 0:
            return

        data = np.asarray(self._seg_layer.data, dtype=np.uint16)
        mask = data == sel
        coords = np.column_stack(np.nonzero(mask))
        if coords.shape[0] < 2:
            QMessageBox.information(self, "Cannot split", "Not enough pixels to split this label.")
            return

        # PCA-based split along main elongation axis
        coords_centered = coords - coords.mean(axis=0)
        cov = np.cov(coords_centered, rowvar=False)
        try:
            eigvals, eigvecs = np.linalg.eigh(cov)
            pc1 = eigvecs[:, np.argmax(eigvals)]
        except Exception:
            pc1 = np.array([1.0, 0.0])

        projections = coords_centered @ pc1
        median = np.median(projections)
        cluster1 = projections > median
        cluster0 = ~cluster1

        if not cluster1.any() or not cluster0.any():
            # fallback: split by half of pixels
            n = coords.shape[0]
            cluster0 = np.zeros(n, dtype=bool)
            cluster0[: n // 2] = True
            cluster1 = ~cluster0

        new_id = self._get_next_label_id()
        x = coords[:, 0]
        y = coords[:, 1]
        data[x[cluster1], y[cluster1]] = new_id
        # cluster0 keeps original label

        self._seg_layer.data = data
        self._seg_layer.selected_label = new_id

    def _on_add_label(self) -> None:
        if self._seg_layer is None or self._seg_layer not in self.viewer.layers:
            QMessageBox.information(self, "No segmentation", "No segmentation layer available.")
            return

        new_id = self._get_next_label_id()
        self._seg_layer.selected_label = int(new_id)

        # make sure the segmentation layer is active and in paint mode
        try:
            self.viewer.layers.selection.active = self._seg_layer
            if hasattr(self._seg_layer, "mode"):
                self._seg_layer.mode = "paint"
        except Exception:
            pass

    def _on_reindex_labels(self) -> None:
        if self._seg_layer is None or self._seg_layer not in self.viewer.layers:
            QMessageBox.information(self, "No segmentation", "No segmentation layer available.")
            return

        data = np.asarray(self._seg_layer.data, dtype=np.uint16)
        if data.size == 0:
            return

        sel = getattr(self._seg_layer, "selected_label", None)

        unique = np.unique(data)
        pos = unique[unique > 0]
        if pos.size == 0:
            return

        pos_sorted = np.sort(pos)
        max_label = int(pos_sorted.max())
        mapping = np.zeros(max_label + 1, dtype=np.uint16)
        mapping[0] = 0
        for new_id, old_id in enumerate(pos_sorted, start=1):
            mapping[int(old_id)] = new_id

        data_new = mapping[data.astype(int)]
        self._seg_layer.data = data_new

        if sel is not None and 0 <= sel < mapping.shape[0]:
            self._seg_layer.selected_label = int(mapping[int(sel)])
        else:
            self._seg_layer.selected_label = 0

    # ------------------------------------------------------------------
    # Activity viewer
    # ------------------------------------------------------------------
    def _on_toggle_activity(self, checked: bool) -> None:
        if not checked:
            dock = getattr(self, "_activity_dock", None)
            if dock is not None:
                try:
                    dock.close()
                except Exception:
                    pass
            self._activity_dock = None
            self._activity_widget = None
            return

        if self.hs is None or self._seg_layer is None or self._seg_layer not in self.viewer.layers:
            QMessageBox.information(
                self,
                "Activity viewer",
                "Need a segmentation layer to show activity.",
            )
            self.activity_btn.setChecked(False)
            return

        if FigureCanvas is None or Figure is None:
            QMessageBox.warning(
                self,
                "Activity viewer",
                "matplotlib is required for the activity viewer.",
            )
            self.activity_btn.setChecked(False)
            return

        try:
            self._activity_widget = ActivityPlotWidget(self.viewer, self.hs, self._seg_layer)
        except Exception as e:
            QMessageBox.critical(self, "Activity viewer", f"Failed to create activity viewer:\n{e}")
            self.activity_btn.setChecked(False)
            self._activity_widget = None
            return

        dock = self.viewer.window.add_dock_widget(self._activity_widget, area="bottom")
        self._activity_dock = dock

    def _setup_shortcuts(self) -> None:
        """Install keyboard shortcuts for label tools."""
        try:
            # Delete selected label
            self._shortcut_delete = QShortcut("Delete", self)
            self._shortcut_delete.setContext(Qt.ApplicationShortcut)
            self._shortcut_delete.activated.connect(self._on_delete_label)
    
            # Split selected label
            self._shortcut_split = QShortcut(QKeySequence("Ctrl+Shift+S"), self)
            self._shortcut_split.setContext(Qt.ApplicationShortcut)
            self._shortcut_split.activated.connect(self._on_split_label)
    
            # Add new label
            self._shortcut_add = QShortcut("Insert", self)
            self._shortcut_add.setContext(Qt.ApplicationShortcut)
            self._shortcut_add.activated.connect(self._on_add_label)
        except Exception:
            # In case shortcuts cannot be created (e.g. in headless tests)
            print("Couldn't create shortcuts")
            pass


class ActivityPlotWidget(QWidget):
    """Small widget showing mean activity over time for a selected label.

    It listens to:
    - segmentation layer's selected_label and data changes
    - viewer's time dimension changes
    and updates the plot accordingly.
    """

    def __init__(
        self,
        viewer: "napari.Viewer",  # type: ignore[name-defined]
        hs: NeuronHyperstack,
        seg_layer,
        parent=None,
    ) -> None:
        if FigureCanvas is None or Figure is None:
            raise RuntimeError("matplotlib is required for ActivityPlotWidget.")

        super().__init__(parent)
        self.viewer = viewer
        self.hs = hs
        self.seg_layer = seg_layer

        self._line = None
        self._time_bar = None

        # theme colors will be synced with napari
        self._theme_fg = "#ffffff"
        self._theme_bg = "#000000"

        self._build_ui()
        self._connect_events()
        self.update_activity()

    def _build_ui(self) -> None:
        layout = QVBoxLayout()
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)

        self.fig = Figure(figsize=(4, 2))
        self.canvas = FigureCanvas(self.fig)
        layout.addWidget(self.canvas)

        self.ax = self.fig.add_subplot(111)
        self.ax.set_xlabel("time index")
        self.ax.set_ylabel("mean activity")

        # apply initial theme based on napari
        self._apply_theme()

        self.setLayout(layout)

    def _connect_events(self) -> None:
        # label and data changes
        try:
            self.seg_layer.events.selected_label.connect(self._on_label_change)
            self.seg_layer.events.data.connect(self._on_segmentation_change)
        except Exception:
            pass

        # time dimension changes
        try:
            self.viewer.dims.events.current_step.connect(self._on_time_change)
        except Exception:
            pass

        # theme changes (sync light/dark with napari)
        try:
            self.viewer.events.theme.connect(self._on_theme_change)
        except Exception:
            pass

        # mouse painting callbacks for live updates while drawing
        self._drag_callback = None
        try:
            def _drag_cb(layer, event):
                """Update activity during drag, with a final update on release.

                Follows napari's mouse_drag_callbacks generator pattern.
                """
                # Only react in paint mode (if available)
                if hasattr(layer, "mode") and layer.mode != "paint":
                    yield
                    return

                # initial mouse press: start drag loop, no update yet
                yield

                # mouse move loop
                while event.type == "mouse_move":
                    self.update_activity()
                    yield

                # mouse release: final update
                self.update_activity()

            self.seg_layer.mouse_drag_callbacks.append(_drag_cb)
            self._drag_callback = _drag_cb
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------
    def _on_label_change(self, event=None) -> None:  # pragma: no cover - GUI callback
        self.update_activity()

    def _on_segmentation_change(self, event=None) -> None:  # pragma: no cover - GUI callback
        self.update_activity()

    def _on_theme_change(self, event=None) -> None:
        self._apply_theme()
        self.canvas.draw_idle()

    def _on_time_change(self, event=None) -> None:  # pragma: no cover - GUI callback
        self._update_time_bar()

    def _apply_theme(self) -> None:
        """Sync the matplotlib canvas theme with the napari viewer theme."""
    
        theme = getattr(self.viewer, "theme", "dark")
        name = str(theme).lower()
        is_dark = "dark" in name
    
        self._theme_bg = "#000000" if is_dark else "#ffffff"
        self._theme_fg = "#ffffff" if is_dark else "#000000"
    
        self.fig.patch.set_facecolor(self._theme_bg)
        self.ax.set_facecolor(self._theme_bg)
    
        for spine in self.ax.spines.values():
            spine.set_color(self._theme_fg)
    
        self.ax.tick_params(colors=self._theme_fg)
        self.ax.xaxis.label.set_color(self._theme_fg)
        self.ax.yaxis.label.set_color(self._theme_fg)
    
        if self._line is not None:
            self._line.set_color(self._theme_fg)
        if self._time_bar is not None:
            self._time_bar.set_color(self._theme_fg)

    # ------------------------------------------------------------------
    # Core logic
    # ------------------------------------------------------------------
    def _get_time_series(self):
        if self.hs is None:
            return None
        if self.seg_layer is None:
            return None

        sel = getattr(self.seg_layer, "selected_label", None)
        if sel is None or sel <= 0:
            return None

        try:
            layer = self.hs.get_layer()  # (T, X, Y)
        except Exception:
            return None

        seg = self.seg_layer.data
        if seg is None or seg.size == 0:
            return None

        mask = seg == sel
        if not mask.any():
            return None

        try:
            ts = layer[:, mask].mean(axis=1)
        except Exception:
            return None
        return ts

    def update_activity(self) -> None:
        ts = self._get_time_series()

        self.ax.cla()
        self.ax.set_xlabel("time index")
        self.ax.set_ylabel("mean activity")

        if ts is None or ts.size == 0:
            self._line = None
            self._time_bar = None
            self.canvas.draw_idle()
            return

        x = np.arange(ts.size)
        color = getattr(self, "_theme_fg", "C0")
        (self._line,) = self.ax.plot(x, ts, color=color)
        self.ax.relim()
        self.ax.autoscale_view()

        self._update_time_bar()
        self.canvas.draw_idle()

    def _update_time_bar(self) -> None:
        if self.ax is None:
            return

        try:
            t_idx = int(self.viewer.dims.current_step[0])
        except Exception:
            t_idx = 0

        if self._time_bar is not None:
            try:
                self._time_bar.remove()
            except Exception:
                pass
            self._time_bar = None

        color = getattr(self, "_theme_fg", "C0")
        self._time_bar = self.ax.axvline(t_idx, linestyle="--", color=color)
        self.canvas.draw_idle()


def create_neuron_segmentation_widget(
    viewer: "napari.Viewer",  # type: ignore[name-defined]
    hyperstack: Optional[NeuronHyperstack] = None,
) -> NeuronSegmentationWidget:
    """Factory for napari to create the widget.

    Example
    -------
    >>> import napari
    >>> from neuron_segmentation_widget import create_neuron_segmentation_widget
    >>> viewer = napari.Viewer()
    >>> w = create_neuron_segmentation_widget(viewer)
    >>> viewer.window.add_dock_widget(w, area='right')
    """

    return NeuronSegmentationWidget(viewer, hyperstack=hyperstack)
