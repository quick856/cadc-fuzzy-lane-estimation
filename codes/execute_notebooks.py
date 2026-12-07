"""Execute all calculation notebooks using this repository's local Python kernel."""
from pathlib import Path
import argparse
import json
import os
import sys
import nbformat
from nbclient import NotebookClient


def execute(root, start=1, end=5):
    root=Path(root).resolve()
    kernel_root=root/'datas/runtime/jupyter/kernels/cadc-local'
    kernel_root.mkdir(parents=True,exist_ok=True)
    kernel={'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],
            'display_name':'CADC repository Python','language':'python'}
    (kernel_root/'kernel.json').write_text(json.dumps(kernel,indent=2),encoding='utf-8')
    os.environ['JUPYTER_PATH']=str(root/'datas/runtime/jupyter')
    os.environ['JUPYTER_RUNTIME_DIR']=str(root/'datas/runtime/jupyter/run')
    os.environ['IPYTHONDIR']=str(root/'datas/runtime/ipython')
    (root/'datas/runtime/jupyter/run').mkdir(parents=True,exist_ok=True)
    report=[]
    for path in sorted((root/'notebooks').glob('*.ipynb')):
        number=int(path.name.split('_')[0])
        if not start<=number<=end:continue
        print(f'Executing {path.name}',flush=True)
        notebook=nbformat.read(path,as_version=4)
        client=NotebookClient(notebook,timeout=14400,kernel_name='cadc-local',resources={'metadata':{'path':str(root)}})
        client.execute()
        nbformat.write(notebook,path)
        count=sum(cell.cell_type=='code' for cell in notebook.cells)
        report.append({'notebook':path.relative_to(root).as_posix(),'executed_code_cells':count,'status':'passed'})
        print(f'Completed {path.name}',flush=True)
    dest=root/'datas/derived/notebook_execution.json'
    previous=json.loads(dest.read_text(encoding='utf-8')) if dest.exists() else []
    combined={r['notebook']:r for r in previous+report}
    dest.write_text(json.dumps(list(combined.values()),ensure_ascii=False,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--start',type=int,default=1);p.add_argument('--end',type=int,default=5)
    a=p.parse_args();execute(a.root,a.start,a.end)
