"""CLRNet DLA34 ONNX inference. No online weights or cached predictions."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from scipy.special import expit

AUGMENTS = ((1., 0, False), (.87, 10, False), (1.14, -11, False),
            (1., 0, True), (1.14, -11, True), (.87, 10, True))

class CLRNet:
    def __init__(self, checkpoint, threshold=.25):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(checkpoint), options,
                                           providers=['CPUExecutionProvider'])
        self.threshold = threshold

    def predict(self, image, variants=range(6), bottom=754):
        image = np.asarray(image)
        height, width = image.shape[:2]
        bottom = min(bottom, height)
        crop = round(bottom * 270 / 590)
        anchor_y = np.linspace(1., 0., 72)
        found = []
        for variant in variants:
            contrast, brightness, mirror = AUGMENTS[variant]
            patch = np.clip(image[crop:bottom].astype(np.float32) * contrast + brightness,
                            0, 255).astype(np.uint8)
            if mirror:
                patch = patch[:, ::-1]
            patch = np.asarray(Image.fromarray(patch).resize((800, 320), Image.Resampling.BICUBIC))
            tensor = patch[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.
            outputs = self.session.run(None, {self.session.get_inputs()[0].name: tensor})
            raw = next(a for a in outputs if a.shape[-1] == 78).reshape(-1, 78)
            scores = expit(raw[:, 1] - raw[:, 0])
            retained = []
            for index in np.argsort(scores)[::-1]:
                if scores[index] < self.threshold or len(retained) == 6:
                    break
                row = raw[index]
                start = int(np.clip(round(row[2] * 71), 0, 71))
                stop = min(start + max(0, round(row[5] * 71)), 72)
                xs = row[6:]
                valid = ((np.arange(72) >= start) & (np.arange(72) < stop)
                         & (xs > 0) & (xs < 1))
                xx = (1-xs[valid] if mirror else xs[valid]) * (width-1)
                yy = anchor_y[valid] * (bottom-crop) + crop
                points = np.column_stack((xx, yy))
                if len(points) < 4:
                    continue
                duplicate = False
                for old in retained:
                    low, high = max(points[:,1].min(),old[:,1].min()), min(points[:,1].max(),old[:,1].max())
                    if high-low < 24:
                        continue
                    ys = np.linspace(low, high, 16)
                    dx = np.interp(ys, points[::-1,1], points[::-1,0])-np.interp(ys,old[::-1,1],old[::-1,0])
                    if np.mean(np.abs(dx)) < 33:
                        duplicate = True
                        break
                if not duplicate:
                    retained.append(points)
                    found.append({'variant': int(variant), 'score': float(scores[index]),
                                  'uv': points.tolist()})
        return found

def infer_sequence(root, frames=None):
    root = Path(root)
    images = root/'datas/cadc/2019_02_27/0027/labeled/image_00/data'
    frames = list(range(100)) if frames is None else list(frames)
    net = CLRNet(root/'checkpoints/culane_dla34.onnx')
    predictions = {}
    for frame in frames:
        with Image.open(images/f'{frame:010d}.png') as source:
            predictions[str(frame)] = net.predict(source.convert('RGB'))
        if frame % 10 == 0:
            print(f'CLRNet frame {frame}: {len(predictions[str(frame)])} candidates', flush=True)
    out = root/'datas/derived'
    out.mkdir(parents=True, exist_ok=True)
    (out/'detections.json').write_text(json.dumps(predictions), encoding='utf-8')
    return predictions
