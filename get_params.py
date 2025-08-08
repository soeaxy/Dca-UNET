import glob
import io
import os
import sys
import warnings

from fvcore.nn import parameter_count_table, FlopCountAnalysis  # noqa: F401,F403
from mmengine.analysis import parameter_count
from mmseg.apis import init_model

import mmseg_custom  # noqa: F401,F403

warnings.filterwarnings('ignore', category=UserWarning)


def _format_size(x: int, sig_figs: int = 4, hide_zero: bool = False) -> str:
    if hide_zero and x == 0:
        return ''

    def fmt(x: float) -> str:
        return f'{{:.{sig_figs}f}}'.format(x).rstrip('0').rstrip('.')

    if abs(x) > 1e5:
        return fmt(x / 1e6) + 'M'
    if abs(x) > 1e2:
        return fmt(x / 1e3) + 'K'
    return str(x)


class DummyFile(io.StringIO):
    def write(self, x): pass


if __name__ == '__main__':
    config_dir = r'configs/l4s'
    config_file = os.path.join(config_dir, r'dcaunet_l4s.py')
    original_stdout = sys.stdout

    # sys.stdout = DummyFile()
    config_name = os.path.splitext(os.path.basename(config_file))[0]
    model = init_model(config_file, device='cuda:0')

    # sys.stdout = original_stdout
    print(parameter_count_table(model, max_depth=3))

    # params = _format_size(parameter_count(model)[''])
    # sys.stdout = original_stdout
    # print(f'{config_name}: {params}')

    # sys.stdout = DummyFile()
    # for config in glob.glob(os.path.join(config_dir, '*.py')):
    #     config_name = os.path.splitext(os.path.basename(config))[0]
    #     model = init_model(config, device='cuda:0')
    #     params = _format_size(parameter_count(model)[''])
    #     sys.stdout = original_stdout
    #     print(f'{config_name}: {params}')
