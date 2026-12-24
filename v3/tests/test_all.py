"""python -m pytest -q tests      (starts the real REST service on a free port)"""
import io, json, os, socket, subprocess, sys, time, urllib.request as U, uuid
import cv2, numpy as np, pytest, torch
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path[:0] = [R, os.path.join(R, 'deploy')]
from engine import Engine
from semirestore.model import RestorationNetV3, load, normalize
from semirestore import sem_sim as S, metrology as M
W = os.path.join(R, 'weights')


@pytest.fixture(scope='session')
def pair():
    r = np.random.default_rng(1); d, info = S.lines(r, pitch=26, duty=.5, sigma=.6, vertical=True)
    st = S.style(r); st.update(space=.2, line=.5, bloom=.35); g = S.render(d, st)
    return g, S.degrade(g, r, .12, .03), info


@pytest.fixture(scope='session')
def eng(): return Engine()


@pytest.fixture(scope='session')
def url():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close()
    q = subprocess.Popen([sys.executable, os.path.join(R, 'deploy', 'serve.py'), str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    u = f'http://127.0.0.1:{p}'
    for _ in range(80):
        try: U.urlopen(u + '/health'); break
        except OSError: time.sleep(.25)
    yield u
    q.terminate()


def post(url, name, data, **f):
    b = uuid.uuid4().hex; body = b''.join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in f.items())
    body += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n\r\n'.encode() + data + f'\r\n--{b}--\r\n'.encode()
    return U.urlopen(U.Request(url + '/restore', body, {'Content-Type': f'multipart/form-data; boundary={b}'}))


psnr = lambda a, b: -10 * np.log10(((a - b) ** 2).mean())


def test_v3_starts_as_v2():
    v2 = load('v2', os.path.join(W, 'model_v2_best.pth')); v3 = RestorationNetV3(); v3.load_state_dict(v2.state_dict(), strict=False)
    x = torch.randn(1, 1, 64, 64)
    with torch.no_grad(): assert torch.equal(v2(x), v3(x))


def test_onnx_matches_pytorch(eng, pair):
    m = load('v3', os.path.join(W, 'model_v3.pth'))
    with torch.no_grad(): y = m(normalize(torch.from_numpy(pair[1])[None, None]))[0, 0].numpy()
    assert np.abs(y - eng(pair[1])[0]).max() < 1e-5


def test_beats_bicubic_and_v2(eng, pair):
    g, l, _ = pair; m = load('v2', os.path.join(W, 'model_v2_best.pth')); b = np.clip(cv2.resize(l, (256, 256), interpolation=cv2.INTER_CUBIC), 0, 1)
    with torch.no_grad(): v2 = m(normalize(torch.from_numpy(l)[None, None]))[0, 0].numpy()
    y = eng(l)[0]; assert psnr(y, g) > psnr(v2, g) > psnr(b, g)


def test_edges_are_measurable(eng, pair):
    g, l, i = pair; assert M.line_metrics(eng(l)[0], g, i['edges'])['epe'] < .5


@pytest.mark.parametrize('hw', [(128, 128), (64, 100), (200, 300), (129, 257), (16, 16)])
def test_any_size(eng, hw):
    y, u = eng(np.random.default_rng(0).random(hw).astype('f4'))
    assert y.shape == u.shape == (2 * hw[0], 2 * hw[1]) and np.isfinite(y).all() and 0 <= y.min() and y.max() <= 1 and (u > 0).all()


def test_tiling_agrees_with_one_pass(eng):
    r = np.random.default_rng(4); d, _ = S.lines(r, pitch=20, duty=.5, sigma=.5); g = S.render(d, S.style(r)); l = S.degrade(g, r, .1, .02)
    big = np.concatenate([l, l[:, ::-1]], 1); y, _ = eng(big); m = load('v3', os.path.join(W, 'model_v3.pth'))
    with torch.no_grad(): z = m(normalize(torch.from_numpy(big)[None, None]))[0, 0].numpy()
    e = np.abs(y - z); assert e.mean() < .01 and e[:, 180:330].mean() < 2 * e.mean() + .002


@pytest.mark.parametrize('bad', [np.zeros((3, 40, 40)), np.zeros(5), np.full((32, 32), np.nan), np.zeros((4, 4))])
def test_bad_arrays(eng, bad):
    with pytest.raises(ValueError): eng(bad)


def test_service(url, eng, pair):
    f = io.BytesIO(); np.save(f, pair[1]); y = np.load(io.BytesIO(post(url, 'a.npy', f.getvalue(), out='npy').read()))
    assert np.abs(y - eng(pair[1])[0]).max() < 1e-6
    p = cv2.imencode('.png', (np.clip(pair[1], 0, 1) * 255).astype('u1'))[1].tobytes(); j = json.load(post(url, 'a.png', p, out='json'))
    assert j['shape'] == [256, 256] and j['mean_halfwidth'] > 0
    assert cv2.imdecode(np.frombuffer(post(url, 'a.png', p).read(), 'u1'), 0).shape == (256, 256)


def test_service_rejects_junk(url):
    with pytest.raises(U.HTTPError) as e: post(url, 'x.png', b'not an image')
    assert e.value.code == 400
    assert json.load(U.urlopen(url + '/health'))['status'] == 'ok'


def test_cli(tmp_path, pair):
    a, b = tmp_path / 'in', tmp_path / 'out'; a.mkdir(); np.save(a / '000001.npy', pair[1])
    for m in ('v3', 'v2', 'v2-retrained'):
        subprocess.run([sys.executable, os.path.join(R, 'run.py'), str(a), str(b), '--model', m], check=True, cwd=tmp_path)
        o = np.load(b / '000001.npy'); assert o.shape == (256, 256) and o.dtype == np.float32
