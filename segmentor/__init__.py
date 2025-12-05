__version__ = "0.1"

from typing import Union, Optional
from pathlib import Path

import napari

from .hyperstack import NeuronHyperstack
from .widgets import NeuronSegmentationWidget

def segmentor(IN: Optional[Union[str, Path, NeuronHyperstack]] = None):
    viewer = napari.Viewer()
    widget = NeuronSegmentationWidget(viewer, IN)
    viewer.window.add_dock_widget(widget, area='right')
    return viewer