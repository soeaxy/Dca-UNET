import mmengine.fileio as fileio

from mmseg.registry import DATASETS
from mmseg.datasets.basesegdataset import BaseSegDataset


@DATASETS.register_module()
class Landslide4senseDataset(BaseSegDataset):
    """Landslide4sense dataset.
    """

    METAINFO = dict(
        classes=('background', 'landslide'),
        palette=[[100, 100, 100], [200, 200, 200]])

    def __init__(self,
                 ann_file='',
                 img_suffix='.tif',
                 seg_map_suffix='.png',
                 reduce_zero_label=False,
                 **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            ann_file=ann_file,
            reduce_zero_label=reduce_zero_label,
            **kwargs)
        assert fileio.exists(self.data_prefix['img_path'], self.backend_args)
