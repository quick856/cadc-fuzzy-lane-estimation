"""One offline entry point: raw CADC -> CLRNet -> geometry -> temporal fusion -> figures."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['data','infer','prepare','track','figures','verify','all'])
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--mc-draws',type=int,default=400)
    args=parser.parse_args();root=args.root.resolve()
    os.environ['MPLCONFIGDIR']=str(root/'datas/runtime/cache/matplotlib')
    os.environ['PROJ_NETWORK']='OFF'
    stages=['data','infer','prepare','track','figures','verify'] if args.stage=='all' else [args.stage]
    for stage in stages:
        print(f'\n[{stage}]',flush=True)
        if stage=='data':
            from codes.release_validation import validate_inputs
            print(json.dumps(validate_inputs(root),ensure_ascii=False,indent=2))
        elif stage=='infer':
            from codes.detector import infer_sequence
            infer_sequence(root)
        elif stage=='prepare':
            subprocess.run([sys.executable,str(root/'codes/prepare_inputs.py'),'--repo-root',str(root),
                            '--stage','all','--output',str(root/'datas/derived/preparation')],check=True,cwd=root)
        elif stage=='track':
            subprocess.run([sys.executable,str(root/'codes/sequence_tracker.py'),'--repo-root',str(root),
                            '--output',str(root/'datas/derived/current'),'--mc-draws',str(args.mc_draws)],check=True,cwd=root)
        elif stage=='figures':
            from codes.export_tables import export
            export(root)
            from codes.visualization import render
            render(root)
        elif stage=='verify':
            from codes.release_validation import verify
            print(json.dumps(verify(root),ensure_ascii=False,indent=2))
            subprocess.run([sys.executable,str(root/'codes/verify_sequence.py'),
                            '--results',str(root/'datas/derived/current')],check=True,cwd=root)
            subprocess.run([sys.executable,str(root/'codes/evaluate_reference.py'),'--root',str(root),
                            '--results',str(root/'datas/derived/current')],check=True,cwd=root)


if __name__=='__main__':main()
