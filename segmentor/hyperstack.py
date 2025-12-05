"""Core utilities for loading neuron hyperstacks and storing segmentation results.

This module defines :class:`NeuronHyperstack`, which

* loads a 4D hyperstack (T, Z, X, Y) from a recording file (currently TIFF)
* or from an HDF5 results file that references the recording
* exposes helpers to access a single z-layer as a 3D time series (T, X, Y)
* computes mean / max projections, local correlation maps, and a rough
  segmentation
* optionally stores and retrieves intermediate results (projections,
  correlation maps, segmentations) in an HDF5 file, one group per Z layer.

The HDF5 layout is::

    /                      (root)
      attrs:
        recording_path: str  # absolute path to the recording
        scaling: float[4]    # (fps, dz, dx, dy)
      /layers
        /0000
          mean:         float32[X, Y]
          max:          float32[X, Y]
          corr:         float32[X, Y]
          segmentation: uint16[X, Y]
        /0001
          ...

You can construct a :class:`NeuronHyperstack` either from a recording
or from an existing results file:

>>> hs = NeuronHyperstack.from_recording('movie.tif', scaling=(fps, dz, dx, dy))
>>> hs = NeuronHyperstack.from_results('movie_segmentation.h5')
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import shutil
import tempfile

import numpy as np

# Optional imports (used at runtime, but not strictly required to import the module)
try:  # tif loading
    import tifffile
except ImportError:  # pragma: no cover - user must install
    tifffile = None  # type: ignore

try:  # HDF5 storage
    import h5py
except ImportError:  # pragma: no cover - user must install
    h5py = None  # type: ignore

# segmentation utilities
from skimage import filters
from skimage.measure import label
from skimage.morphology import remove_small_objects, dilation, erosion, footprint_rectangle, area_closing
from skimage.segmentation import relabel_sequential

from tqdm import tqdm


@dataclass
class NeuronHyperstack:
    """Utility around a 4D neuron recording hyperstack.

    Parameters
    ----------
    path:
        Path to the hyperstack on disk. This can be either the path to
        the **recording** (currently supports TIFF files: `.tif` / `.tiff`)
        or the path to an **HDF5 results file** (extension `.h5` / `.hdf5`).
    scaling:
        Tuple ``(fps, dz, dx, dy)`` where ``fps`` is frames per second
        and ``dz, dx, dy`` are spatial scales in microns per pixel.
        When loading from an HDF5 file, this is overridden by the value
        stored in the file (if present).
    """

    path: Union[str, Path]
    scaling: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    overwrite_results: bool = False

    data: np.ndarray = field(init=False, repr=False)
    current_z: int = field(default=0, init=False)

    # paths
    recording_path: Path = field(init=False)
    results_path: Optional[Path] = field(default=None, init=False)
    backup_path: Optional[Path] = field(default=None, init=False)


    def __post_init__(self) -> None:
        path = Path(self.path)
        if not path.exists():
            raise FileNotFoundError(path)

        suffix = path.suffix.lower()
        if suffix in {".tif", ".tiff"}:
            self._init_from_recording(path, overwrite=self.overwrite_results)
        elif suffix in {".h5", ".hdf5"}:
            self._init_from_results(path, overwrite=self.overwrite_results)
        else:
            raise ValueError(
                f"Unsupported file extension '{suffix}'. Expected a recording (.tif/.tiff) "
                f"or results file (.h5/.hdf5)."
            )

    # ------------------------------------------------------------------
    # Alternative constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_recording(
        cls,
        recording_path: Union[str, Path],
        scaling: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
        overwrite: bool = False,
    ) -> "NeuronHyperstack":
        """Construct from a recording file (e.g. `.tif`)."""

        return cls(path=recording_path, scaling=scaling, overwrite_results=overwrite)

    @classmethod
    def from_results(cls, results_path: Union[str, Path], overwrite: bool = False) -> "NeuronHyperstack":
        """Construct from an existing HDF5 results file (`.h5` / `.hdf5`)."""

        return cls(path=results_path, overwrite_results=overwrite)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def time_step(self) -> float:
        """Time step between frames in seconds (derived from FPS)."""

        fps = float(self.scaling[0])
        return 1.0 / fps if fps > 0 else 1.0

    @property
    def scale_txy(self) -> Tuple[float, float, float]:
        """Scale for (T, X, Y) layers: (dt, micron_per_pixel_X, micron_per_pixel_Y)."""

        _, _, sx, sy = self.scaling
        return (self.time_step, float(sx), float(sy))

    @property
    def scale_xy(self) -> Tuple[float, float]:
        """Scale for (X, Y) layers: (micron_per_pixel_X, micron_per_pixel_Y)."""

        _, _, sx, sy = self.scaling
        return (float(sx), float(sy))

    # ------------------------------------------------------------------
    # Internal initialisation helpers
    # ------------------------------------------------------------------
    def _init_from_recording(self, recording_path: Path, overwrite: bool = False) -> None:
        """Initialise the instance from a recording file."""

        self.recording_path = recording_path
        self.results_path = None
        self.backup_path = None

        data = self._load_hyperstack(recording_path)
        if data.ndim != 4:
            raise ValueError(
                f"Expected a 4D array with shape (T, Z, X, Y), got shape {data.shape}."
            )

        self.data = np.asarray(data)
        self.n_t, self.n_z, self.n_x, self.n_y = self.data.shape  # type: ignore[attr-defined]
        self.current_z = 0

        # automatically create an HDF5 results file for this recording
        self._create_results_file(overwrite=overwrite)
        print(f"Results file initialised at: {self.results_path}")

    def _init_from_results(self, results_path: Path, overwrite: bool = False) -> None:
        """Initialise the instance from an HDF5 results file.

        This will:
        * create a backup of the `.h5` in the OS temp directory
        * read the recording path and scaling from the file
        * load the recording data from disk
        """

        if h5py is None:
            raise ImportError("h5py is required to load results from an HDF5 file.")

        self.results_path = results_path

        # backup in OS-specific temporary folder
        tmpdir = Path(tempfile.gettempdir())
        backup_name = results_path.name.replace(".h5", "") + "_backup.h5"
        backup_path = tmpdir / backup_name
        shutil.copy2(results_path, backup_path)
        self.backup_path = backup_path
        print(f"Backup of results file created at: {backup_path}")

        # read metadata from HDF5
        with h5py.File(results_path, "r") as f:
            rec_path_str = f.attrs.get("recording_path")
            if rec_path_str is None:
                raise ValueError(
                    "HDF5 file is missing required attribute 'recording_path'."
                )

            scaling = f.attrs.get("scaling", None)
            if scaling is not None:
                # override current scaling
                tup = tuple(float(x) for x in scaling)
                if len(tup) != 4:
                    raise ValueError(
                        "HDF5 attribute 'scaling' must have length 4 (fps, dz, dx, dy)."
                    )
                self.scaling = tup  # type: ignore[assignment]

        rec_path = Path(rec_path_str)
        if not rec_path.is_absolute():
            rec_path = (results_path.parent / rec_path).resolve()
        self.recording_path = rec_path

        if not self.recording_path.exists():
            raise FileNotFoundError(
                f"Recording referenced in HDF5 not found: {self.recording_path}"
            )

        data = self._load_hyperstack(self.recording_path)
        if data.ndim != 4:
            raise ValueError(
                f"Expected a 4D array with shape (T, Z, X, Y), got shape {data.shape}."
            )

        self.data = np.asarray(data)
        self.n_t, self.n_z, self.n_x, self.n_y = self.data.shape  # type: ignore[attr-defined]
        self.current_z = 0

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    @staticmethod
    def _load_tiff(path: Path) -> np.ndarray:
        """Load a TIFF hyperstack from ``path``.

        The result is returned as a NumPy array. No axis reordering is
        performed here; we assume it is already (T, Z, X, Y).
        """

        if tifffile is None:
            raise ImportError("tifffile is required to load TIFF hyperstacks.")

        with tifffile.TiffFile(str(path)) as tif:
            arr = tif.asarray()
        return arr

    def _load_hyperstack(self, path: Path) -> np.ndarray:
        """Dispatch to the appropriate loader based on file extension."""

        ext = path.suffix.lower()
        if ext in {".tif", ".tiff"}:
            return self._load_tiff(path)
        raise ValueError(f"Unsupported recording file extension '{ext}' for path {path}.")

    # ------------------------------------------------------------------
    # HDF5 helpers
    # ------------------------------------------------------------------
    def _create_results_file(
        self,
        path: Optional[Union[str, Path]] = None,
        overwrite: bool = False,
    ) -> Path:
        """Create (or initialise) an HDF5 results file for this recording.

        The file will contain the absolute recording path, the current
        scaling tuple, and a top-level ``/layers`` group. Per-layer
        datasets (mean, max, corr, segmentation) are added lazily as
        they are computed.

        Parameters
        ----------
        path:
            Optional explicit path to the results file. If ``None``, a
            default name ``<recording_stem>_segmentation.h5`` is used in
            the same directory as the recording.
        overwrite:
            If ``True``, existing files are overwritten. Otherwise we
            open an existing file in append mode if it exists.
        """

        if h5py is None:
            raise ImportError("h5py is required to create an HDF5 results file.")

        if path is None:
            base = getattr(self, "recording_path", Path(self.path))
            base = Path(base)
            filename = base.stem + "_segmentation.h5"
            results_path = base.with_name(filename)
        else:
            results_path = Path(path)

        mode = "w" if overwrite or not results_path.exists() else "a"

        with h5py.File(results_path, mode) as f:
            f.attrs["recording_path"] = str(self.recording_path.resolve())
            f.attrs["scaling"] = np.asarray(self.scaling, dtype=np.float64)
            if "layers" not in f:
                f.create_group("layers")

        self.results_path = results_path
        return results_path

    # internal helpers -------------------------------------------------
    def _normalise_z(self, z_index: Optional[int] = None) -> int:
        if z_index is None:
            z_index = self.current_z
        if not (0 <= z_index < self.n_z):
            raise IndexError(f"z_index must be in [0, {self.n_z - 1}], got {z_index}.")
        return int(z_index)

    def _save_layer_dataset(
        self,
        name: str,
        value: np.ndarray,
        z_index: Optional[int] = None,
    ) -> None:
        if self.results_path is None or h5py is None:
            return

        z = self._normalise_z(z_index)
        with h5py.File(self.results_path, "a") as f:
            layers = f.require_group("layers")
            grp = layers.require_group(f"{z:04d}")
            if name in grp:
                del grp[name]
            grp.create_dataset(name, data=value, compression="gzip")

    def _load_layer_dataset(
        self,
        name: str,
        z_index: Optional[int] = None,
    ) -> Optional[np.ndarray]:
        if self.results_path is None or h5py is None:
            return None

        z = self._normalise_z(z_index)
        with h5py.File(self.results_path, "r") as f:
            if "layers" not in f:
                return None
            layers = f["layers"]
            grp_name = f"{z:04d}"
            if grp_name not in layers:
                return None
            grp = layers[grp_name]
            if name not in grp:
                return None
            return grp[name][...]


    # ------------------------------------------------------------------
    # Basic accessors
    # ------------------------------------------------------------------
    def set_z_layer(self, z_index: int) -> None:
        """Set the current Z layer.

        Parameters
        ----------
        z_index:
            Index of the Z plane (0-based, must be in ``[0, n_z - 1]``).
        """

        if not (0 <= z_index < self.n_z):
            raise IndexError(f"z_index must be in [0, {self.n_z - 1}], got {z_index}.")
        self.current_z = int(z_index)

    def get_layer(self, z_index: Optional[int] = None) -> np.ndarray:
        """Return a single Z plane as a (T, X, Y) array.

        Parameters
        ----------
        z_index:
            If provided, returns that layer; otherwise uses ``current_z``.
        """

        z = self._normalise_z(z_index)
        # shape: (T, X, Y)
        return self.data[:, z, :, :]

    # ------------------------------------------------------------------
    # Projections
    # ------------------------------------------------------------------
    def mean_projection(self, z_index: Optional[int] = None) -> np.ndarray:
        """Mean projection over time for the given Z layer.

        If a results file is attached and caching is enabled for this
        dataset, this will first try to load the projection from HDF5
        and, if not present, compute and store it.

        Returns
        -------
        proj : np.ndarray
            2D array with shape (X, Y).
        """

        z = self._normalise_z(z_index)

        if self.results_path is not None:
            cached = self._load_layer_dataset("mean", z)
            if cached is not None:
                return cached.astype(np.float32, copy=False)

        layer = self.get_layer(z)
        proj = layer.mean(axis=0).astype(np.float32, copy=False)

        if self.results_path is not None:
            self._save_layer_dataset("mean", proj, z)

        return proj

    def max_projection(self, z_index: Optional[int] = None) -> np.ndarray:
        """Max projection over time for the given Z layer.

        If a results file is attached, this will first try to load the
        projection from HDF5 and, if not present, compute and store it.

        Returns
        -------
        proj : np.ndarray
            2D array with shape (X, Y).
        """

        z = self._normalise_z(z_index)

        if self.results_path is not None:
            cached = self._load_layer_dataset("max", z)
            if cached is not None:
                return cached.astype(np.float32, copy=False)

        layer = self.get_layer(z)
        proj = layer.max(axis=0).astype(np.float32, copy=False)

        if self.results_path is not None:
            self._save_layer_dataset("max", proj, z)

        return proj

    # ------------------------------------------------------------------
    # Local correlation map
    # ------------------------------------------------------------------
    def local_correlation_map(
        self,
        z_index: Optional[int] = None,
        neighbor_mode: str = "8",
        use_cache: bool = True,
    ) -> np.ndarray:
        """Local correlation map for the given Z layer.

        For each pixel, we compute the mean Pearson correlation of its
        time-series with its spatial neighbors.

        Notes
        -----
        * ``neighbor_mode='4'`` uses 4-connected neighbors (up, down, left, right).
        * ``neighbor_mode='8'`` uses 8-connected neighbors (adds diagonals).
        * The computation is vectorized and should scale reasonably to
          typical light-sheet volumes, but can still be heavy for very
          large datasets.
        """

        z = self._normalise_z(z_index)

        # HDF5 cache: if requested, reuse any precomputed correlation map
        if self.results_path is not None and use_cache:
            cached = self._load_layer_dataset("corr", z)
            if cached is not None:
                return cached.astype(np.float32, copy=False)

        layer = self.get_layer(z)  # (T, X, Y)
        data = layer.astype(np.float32, copy=False)

        # Standardize along time axis to turn correlation into a simple
        # mean of products.
        mean_t = data.mean(axis=0, keepdims=True)
        std_t = data.std(axis=0, ddof=1, keepdims=True)
        eps = 1e-8
        zdata = (data - mean_t) / (std_t + eps)  # (T, X, Y)

        T, X, Y = zdata.shape
        corr_sum = np.zeros((X, Y), dtype=np.float32)
        neighbor_count = np.zeros((X, Y), dtype=np.float32)

        # Helper to accumulate correlation for a pairwise neighbor offset.
        def accumulate(dx: int, dy: int) -> None:
            # We compute correlations between all pairs (i, j) and
            # (i + dx, j + dy), then add the same value to both pixels'
            # running sums, so each pixel's value is the mean over all
            # of its neighbors.
            x0_start = max(0, -dx)
            x0_end = min(X, X - dx)
            y0_start = max(0, -dy)
            y0_end = min(Y, Y - dy)
            x1_start = x0_start + dx
            x1_end = x0_end + dx
            y1_start = y0_start + dy
            y1_end = y0_end + dy

            if x0_start >= x0_end or y0_start >= y0_end:
                return  # no valid region

            a = zdata[:, x0_start:x0_end, y0_start:y0_end]
            b = zdata[:, x1_start:x1_end, y1_start:y1_end]
            # mean over time axis -> correlation
            corr = (a * b).mean(axis=0)  # (x_range, y_range)

            corr_sum[x0_start:x0_end, y0_start:y0_end] += corr
            corr_sum[x1_start:x1_end, y1_start:y1_end] += corr

            neighbor_count[x0_start:x0_end, y0_start:y0_end] += 1
            neighbor_count[x1_start:x1_end, y1_start:y1_end] += 1

        # 4-connected neighbors
        accumulate(-1, 0)
        accumulate(1, 0)
        accumulate(0, -1)
        accumulate(0, 1)

        if neighbor_mode == "8":
            accumulate(-1, -1)
            accumulate(-1, 1)
            accumulate(1, -1)
            accumulate(1, 1)
        elif neighbor_mode != "4":
            raise ValueError("neighbor_mode must be '4' or '8'.")

        # Avoid division by zero for isolated pixels (should not happen
        # with this neighborhood definition, but just in case).
        with np.errstate(divide="ignore", invalid="ignore"):
            corr_map = np.zeros_like(corr_sum)
            mask = neighbor_count > 0
            corr_map[mask] = corr_sum[mask] / neighbor_count[mask]

        if self.results_path is not None:
            self._save_layer_dataset("corr", corr_map, z)

        return corr_map

    # ------------------------------------------------------------------
    # Rough segmentation
    # ------------------------------------------------------------------
    def precompute_segmentation(
        self,
        z_index: Optional[int] = None,
        threshold: Optional[float] = None,
        min_diam: int = 3,
        footprint_size: int = 4,
        neighbor_mode: str = "8",
        use_cache: bool = False,
    ) -> np.ndarray:
        """Segment a single Z layer from its local correlation map.

        Parameters
        ----------
        z_index:
            Z layer index to segment. If ``None``, uses ``current_z``.
        threshold:
            Correlation threshold. If ``None``, a local threshold is
            estimated with :func:`skimage.filters.threshold_local`.
        min_diam:
            Minimum neuron diameter (in microns). This is converted to a
            minimum area in pixels using :attr:`scale_xy`.
        footprint_size:
            Size (in pixels) of the square footprint used for basic
            morphological smoothing.
        neighbor_mode:
            Passed through to :meth:`local_correlation_map`.
        use_cache:
            If ``True`` and a results file is attached, tries to reuse a
            previously stored segmentation from the HDF5 file instead of
            recomputing it.

        Returns
        -------
        labels : np.ndarray
            2D array of dtype ``uint16`` with 0 as background and each
            neuron assigned a unique label > 0.
        """

        z = self._normalise_z(z_index)

        # HDF5 cache for segmentation
        if self.results_path is not None and use_cache:
            cached = self._load_layer_dataset("segmentation", z)
            if cached is not None:
                return cached.astype(np.uint16, copy=False)

        # # correlation map (may itself be cached in HDF5 if requested)
        # corr_map = self.local_correlation_map(
        #     z_index=z, neighbor_mode=neighbor_mode, use_cache=True
        # )
        
        # min_area = self._ball_area(min_diam)

        # if threshold is None:
        #     threshold = filters.threshold_local(
        #         corr_map, 
        #         block_size=min_area, 
        #         method="gaussian"
        #     )

        # # foreground mask
        # mask = corr_map > threshold
        
        # if mask.any():
        #     mask = remove_small_objects(mask, min_size=min_area)
        mask = self._segmentation_mask(z, threshold, min_diam, neighbor_mode)

        fp = footprint_rectangle((footprint_size,footprint_size))
        labels_int = label(mask, connectivity=1)
        labels_int = area_closing(labels_int, connectivity=2)
        labels_int = erosion(labels_int, footprint=fp)
        labels_int = dilation(labels_int, footprint=fp)
        labels_int = remove_small_objects(labels_int, self._ball_area(min_diam))
        
        max_label = int(labels_int.max())
        uint16_max = np.iinfo(np.uint16).max

        # Map to uint16. If there are more than 65535 labels we clip.
        if max_label > uint16_max:
            labels_uint16 = np.zeros_like(labels_int, dtype=np.uint16)
            nonzero = labels_int > 0
            labels_uint16[nonzero] = np.minimum(labels_int[nonzero], uint16_max).astype(
                np.uint16
            )
        else:
            labels_uint16 = labels_int.astype(np.uint16, copy=False)

        labels_uint16 = self._reindex(labels_uint16)
        
        if self.results_path is not None:
            self._save_layer_dataset("segmentation", labels_uint16, z)

        return labels_uint16

    def precompute_segmentation_all_layers(
        self,
        threshold: Optional[float] = None,
        min_diam: int = 3,
        footprint_size: int = 4,
        neighbor_mode: str = "8",
        use_cache: bool = False,
    ) -> None:
        """Run :method:`precompute_segmentation` on all Z layers.

        All segmentation results are stored in the attached HDF5 file
        (if any). A progress bar is shown using :mod:`tqdm` when
        available.
        """
        prev_z = self.current_z

        iterable = range(self.n_z)
        iterable = tqdm(iterable, desc="Precomputing segmentation", unit="plane")

        for z in iterable:
            self.precompute_segmentation(
                z_index=z,
                threshold=threshold,
                min_diam=min_diam,
                footprint_size=footprint_size,
                neighbor_mode=neighbor_mode,
                use_cache=use_cache,
            )

        self.current_z = prev_z

    def _segmentation_mask(
        self,
        z_index: Optional[int] = None,
        threshold: Optional[float] = None,
        min_diam: int = 3,
        neighbor_mode: str = "8",
    ) -> np.ndarray:
        z = self._normalise_z(z_index)
        
        corr_map = self.local_correlation_map(
            z_index=z, neighbor_mode=neighbor_mode, use_cache=True
        )
        min_area = self._ball_area(min_diam)
        
        if threshold is None:
            threshold = filters.threshold_local(
                corr_map, 
                block_size=min_area, 
                method="gaussian"
            )

        mask = corr_map > threshold
        
        if mask.any():
            mask = remove_small_objects(mask, min_size=min_area)

        return mask
        

    def extract_fluo_tseries(self, z_index: Optional[int] = None):
        """Extract mean fluorescence from segmented ROIs.

        Parameters
        ----------
        z_index:
            Z layer index to segment. If ``None``, uses ``current_z``.

        Returns
        -------
        fluo : np.ndarray
            2D array ``neuron x time`` of dtype ``float64``, the mean fluo of neurons.
        """
        z = self._normalise_z(z_index)
        
        labs = self.precompute_segmentation(z_index=z_index, use_cache=True)
        lbs = np.sort(np.unique(labs))[1:]
        
        layer = self.get_layer(z_index=z_index)

        fluo = []
        for l in lbs:
            ix, iy = np.where(labs == l)
            a = layer[:,ix,iy]
            fluo.append(a.mean(axis=1))
        return np.array(fluo)


    def _reindex(self, labels:np.ndarray) -> np.ndarray:
        return relabel_sequential(labels)[0]

    def _ball_area(self, diameter:float) -> float:
        return 3.14*(diameter/self.scale_xy[0]/2)**2