# Copyright (c) OpenMMLab. All rights reserved.
from .bijie import BijieDataset
from .gdcld import GdCldDataset
from .hr_gldd import HrGlddDataset
from .landslide4sense import Landslide4senseDataset

__all__ = [
    'Landslide4senseDataset', 'HrGlddDataset', 'BijieDataset', 'GdCldDataset'
]
