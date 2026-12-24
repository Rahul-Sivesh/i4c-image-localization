"""REST service.   python deploy/serve.py [port]
GET /            upload page          GET /health      status
POST /restore    file=<.npy|.png|.jpg|.tif>  &out=png|npy|unc.png|unc.npy|json"""
import base64, io, os, sys, time
import cv2, numpy as np
from flask import Flask, request, jsonify, send_file
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from engine import Engine

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32 << 20
eng = Engine()
N = dict(ok=0, bad=0, ms=0.)
PAGE = """<!doctype html><meta name=viewport content="width=device-width"><title>SEM restore</title><style>body{font:16px/1.5 system-ui;max-width:960px;margin:32px auto;padding:0 16px}img{width:100%;image-rendering:pixelated}div.g{display:grid;grid-template-columns:1fr 1fr;gap:16px}</style>
<h1>SEM image restoration</h1><p>Choose a noisy grayscale .npy, .png, .jpg or .tif. The service returns a denoised image at twice the size and a map of where not to trust it.</p>
<input type=file id=f><p id=s></p><div class=g><figure><img id=a><figcaption>Restored</figcaption></figure><figure><img id=b><figcaption>Expected error (brighter = less certain)</figcaption></figure></div>
<script>f.onchange=async()=>{s.textContent='Working';const d=new FormData;d.append('file',f.files[0]);d.append('out','json');const r=await fetch('restore',{method:'POST',body:d}),j=await r.json();if(!r.ok){s.textContent=j.error;return}a.src='data:image/png;base64,'+j.restored_png;b.src='data:image/png;base64,'+j.uncertainty_png;s.textContent=`${j.shape[1]} x ${j.shape[0]} pixels in ${j.ms.toFixed(0)} ms, mean 90% error band ±${j.mean_halfwidth.toFixed(3)}`}</script>"""


def png(a, top=1.):
    return cv2.imencode('.png', (np.clip(a / top, 0, 1) * 255 + .5).astype('u1'))[1].tobytes()


@app.get('/')
def home(): return PAGE


@app.get('/health')
def health(): return jsonify(status='ok', model='RestorationNetV3', served=N['ok'], rejected=N['bad'], mean_ms=N['ms'] / max(1, N['ok']))


@app.post('/restore')
def restore():
    try:
        f = request.files.get('file')
        if f is None: raise ValueError('send the image as form field "file"')
        raw = f.read()
        if raw[:6] == b'\x93NUMPY': a = np.load(io.BytesIO(raw), allow_pickle=False)
        else:
            a = cv2.imdecode(np.frombuffer(raw, 'u1'), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
            if a is None: raise ValueError('not a readable .npy or image file')
        t = time.perf_counter(); y, u = eng(a); ms = (time.perf_counter() - t) * 1e3
    except Exception as e:
        N['bad'] += 1
        return jsonify(error=str(e)), 400
    N['ok'] += 1; N['ms'] += ms
    out = request.form.get('out', 'png')
    if out == 'json':
        b = lambda z: base64.b64encode(z).decode()
        return jsonify(shape=list(y.shape), ms=ms, mean_halfwidth=float(u.mean()), restored_png=b(png(y)), uncertainty_png=b(png(u, .25)))
    z = u if out.startswith('unc') else y
    if out.endswith('npy'):
        q = io.BytesIO(); np.save(q, z); q.seek(0)
        return send_file(q, mimetype='application/octet-stream', download_name='out.npy')
    return send_file(io.BytesIO(png(z, .25 if out.startswith('unc') else 1.)), mimetype='image/png')


if __name__ == '__main__':
    app.run('0.0.0.0', int(sys.argv[1]) if len(sys.argv) > 1 else 8000, threaded=True)
