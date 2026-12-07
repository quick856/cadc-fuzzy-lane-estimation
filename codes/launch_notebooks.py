"""Start JupyterLab with a freshly registered repository-local Python kernel."""
from pathlib import Path
import json,os,subprocess,sys

root=Path(__file__).resolve().parents[1]
runtime=root/'datas/runtime'
for name,subdir in {'JUPYTER_CONFIG_DIR':'config/jupyter','JUPYTER_RUNTIME_DIR':'cache/jupyter',
                    'JUPYTER_DATA_DIR':'jupyter','JUPYTER_PATH':'jupyter',
                    'IPYTHONDIR':'ipython','MPLCONFIGDIR':'cache/matplotlib'}.items():
    path=runtime/subdir;path.mkdir(parents=True,exist_ok=True);os.environ[name]=str(path)
os.environ['PROJ_NETWORK']='OFF'
kernel=runtime/'jupyter/kernels/cadc-local';kernel.mkdir(parents=True,exist_ok=True)
(kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
    'display_name':'CADC repository Python','language':'python'},indent=2),encoding='utf-8')
subprocess.run([sys.executable,'-m','jupyterlab',f'--ServerApp.root_dir={root}'],cwd=root,check=True)
