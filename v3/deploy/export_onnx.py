"""Export V3 (image + uncertainty) to ONNX, check it against PyTorch, and time both on CPU."""
import sys, os, time, json, numpy as np, torch, onnxruntime as ort
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from semirestore.model import load, normalize
W = sys.argv[1] if len(sys.argv) > 1 else 'weights/model_v3.pth'
O = sys.argv[2] if len(sys.argv) > 2 else 'weights/model_v3.onnx'


class Wrap(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x):
        y, lb = s.m(normalize(x), True)
        return y, lb.exp()


m = Wrap(load('v3', W)).eval()
x = torch.rand(1, 1, 128, 128)
torch.onnx.export(m, (x,), O, input_names=['image'], output_names=['restored', 'scale'], opset_version=17, dynamo=False)
s = ort.InferenceSession(O, providers=['CPUExecutionProvider'])
with torch.no_grad():
    a = m(x)
b = s.run(None, {'image': x.numpy()})
r = dict(max_abs_diff=float(np.abs(a[0].numpy() - b[0]).max()), onnx_mb=os.path.getsize(O) / 2 ** 20)
t = []
for _ in range(30):
    t0 = time.perf_counter(); s.run(None, {'image': x.numpy()}); t.append(time.perf_counter() - t0)
r['onnx_cpu_ms'] = float(np.median(t) * 1e3)
print(json.dumps(r)); json.dump(r, open(os.path.join(os.path.dirname(O), 'export_report.json'), 'w'))
