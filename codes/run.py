"""Run the local, self-contained CADC lane-estimation stages."""
from pathlib import Path
import argparse
import json
import sys

if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['infer','estimate','figures','compare','all','verify'])
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--bootstrap',type=int,default=200)
    args=parser.parse_args();root=args.root.resolve()
    if args.stage in ['infer','all']:
        from codes.detector import infer_sequence
        infer_sequence(root)
    if args.stage in ['estimate','all']:
        from codes.estimation import estimate_sequence
        estimate_sequence(root,{'bootstrap_replicates':args.bootstrap})
    if args.stage in ['figures','all']:
        from codes.figures import plot_all
        plot_all(root)
    if args.stage in ['compare','all']:
        from codes.motion_fusion import run, verify as verify_comparison
        from codes.comparison_figures import plot_comparison
        destination=root/'datas/derived/motion_fusion'
        run(root,destination,args.bootstrap)
        plot_comparison(root,destination,root/'figs/final/motion_fusion')
        print(json.dumps(verify_comparison(destination),indent=2))
    if args.stage=='verify':
        from codes.validation import verify
        print(json.dumps(verify(root),ensure_ascii=False,indent=2))
        if (root/'datas/derived/motion_fusion/comparison_summary.json').exists():
            from codes.motion_fusion import verify as verify_comparison
            print(json.dumps(verify_comparison(root/'datas/derived/motion_fusion'),indent=2))

if __name__=='__main__': main()
