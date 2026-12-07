"""Portable runtime imports, exact versions, offline geometry, ONNX, and kernel smoke test."""
from pathlib import Path
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo-root', type=Path, default=Path(sys.executable).resolve().parents[3])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--kernel', action='store_true')
    parser.add_argument('--onnx', action='store_true')
    args = parser.parse_args()
    root = args.repo_root.resolve()
    runtime = root / 'datas/runtime/python'
    assert Path(sys.executable).resolve().is_relative_to(runtime), 'Executable is outside the bundled runtime'
    for item in sys.path:
        assert Path(item).resolve().is_relative_to(root), ('External import path', item)
    inventory = json.loads((root / 'datas/installers/wheel_inventory.json').read_text(encoding='utf8'))
    actual = {}
    for item in inventory['packages']:
        version = importlib.metadata.version(item['name'])
        assert version == item['version'], (item['name'], version, item['version'])
        actual[item['name']] = version
    modules = {}
    for name in ['numpy', 'scipy', 'pandas', 'PIL', 'matplotlib', 'yaml', 'pyproj', 'onnxruntime', 'cv2',
                 'onnx', 'nbformat', 'nbclient', 'ipykernel', 'jupyterlab', 'notebook', 'jupyter_server',
                 'win32api', 'pythoncom', 'ssl', 'sqlite3']:
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        assert path.is_relative_to(runtime), (name, str(path))
        modules[name] = str(path.relative_to(root))
    from pyproj import Transformer
    xy = Transformer.from_crs('EPSG:4326', 'EPSG:32617', always_xy=True).transform(-80.54, 43.47)
    report = dict(python_version=sys.version, executable=str(sys.executable), runtime_isolated=True,
                  imported_modules=modules, locked_versions=actual, offline_projection_result=xy)
    from PIL import ImageFont
    font_path = root / 'datas/runtime/fonts/NotoSansCJKsc-Regular.otf'
    font = ImageFont.truetype(str(font_path), 24)
    report['bundled_chinese_font'] = dict(path=str(font_path.relative_to(root)),
                                         bounding_box=font.getbbox('左右标线与车道中心'))
    if args.onnx:
        import numpy as np
        import onnxruntime as ort
        model = root / 'checkpoints/culane_dla34.onnx'
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(model), options, providers=['CPUExecutionProvider'])
        tensor = np.zeros((1, 3, 320, 800), dtype=np.float32)
        result = session.run(None, {session.get_inputs()[0].name: tensor})
        report['onnx'] = dict(sha256=hashlib.sha256(model.read_bytes()).hexdigest(), providers=session.get_providers(),
                              input_shapes=[x.shape for x in session.get_inputs()],
                              output_shapes=[list(x.shape) for x in result], all_finite=all(np.isfinite(x).all() for x in result))
        assert report['onnx']['all_finite']
    if args.kernel:
        import nbformat
        from nbclient import NotebookClient
        notebook = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(
            "import sys, numpy, cv2, onnxruntime, pyproj\nprint(sys.executable)\nprint(numpy.__version__)\n")])
        # Jupyter needs local loopback sockets; no internet connection is used.
        NotebookClient(notebook, timeout=60, startup_timeout=30, kernel_name='python3', resources={'metadata': {'path': str(root)}}).execute()
        output = ''.join(o.get('text', '') for o in notebook.cells[0].outputs)
        assert str(runtime / 'python.exe').lower() in output.lower(), output
        report['kernel_output'] = output
    encoded = json.dumps(report, ensure_ascii=False, indent=2, default=lambda x: bool(x))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding='utf8')
    print(encoded)


if __name__ == '__main__':
    main()
