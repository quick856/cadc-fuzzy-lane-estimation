"""Keep runtime state in this portable application; never use user site-packages."""
from pathlib import Path
import os
import sys

_python = Path(sys.executable).resolve().parent
_runtime = _python.parent
for _key, _relative in {
    'JUPYTER_CONFIG_DIR': 'config/jupyter',
    'JUPYTER_RUNTIME_DIR': 'cache/jupyter',
    'IPYTHONDIR': 'cache/ipython',
    'MPLCONFIGDIR': 'cache/matplotlib',
}.items():
    _folder = _runtime / _relative
    _folder.mkdir(parents=True, exist_ok=True)
    os.environ[_key] = str(_folder)
os.environ['JUPYTER_DATA_DIR'] = str(_python / 'share/jupyter')
os.environ['JUPYTER_PATH'] = str(_python / 'share/jupyter')
os.environ['PROJ_NETWORK'] = 'OFF'
os.environ['PATH'] = str(_python) + os.pathsep + str(_python / 'Scripts') + os.pathsep + os.environ.get('PATH', '')
sys.dont_write_bytecode = True
