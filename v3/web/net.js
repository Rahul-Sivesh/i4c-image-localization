// RestorationNet V3 in TensorFlow.js. Input: Float32Array (H*W, 0..1 nominal). Same weights as the Python model.
(function (g) {
  const MEAN = 0.433536, STD = 0.284787;
  function half(h) { const s = h & 32768 ? -1 : 1, e = h >> 10 & 31, f = h & 1023; return e ? s * 2 ** (e - 15) * (1 + f / 1024) : s * 2 ** -14 * f / 1024; }
  g.loadNet = function (tf, J) {
    const bin = atob(J.data), n = bin.length / 2, all = new Float32Array(n), W = {};
    for (let i = 0; i < n; i++) all[i] = half(bin.charCodeAt(2 * i) | bin.charCodeAt(2 * i + 1) << 8);
    for (const k in J.tensors) { const [s, o] = J.tensors[k]; W[k] = tf.tensor(all.slice(o, o + s.reduce((a, b) => a * b, 1)), s); }
    const conv = (x, k, st = 1) => tf.add(tf.conv2d(x, W[k + '.weight'], st, st > 1 ? 'valid' : 'same'), W[k + '.bias']);
    const dense = (x, k) => tf.add(tf.matMul(x, W[k + '.weight']), W[k + '.bias']);
    function rc(x, j, keep) {
      const p = `rc.${j}.`, t = conv(conv(x, p + 'reduce'), p + 'embed', 4), [, H, Wd] = t.shape, N = H * Wd;
      const f = t.reshape([N, 64]), m = f.mean(1, true), v = f.sub(m).square().mean(1, true);
      const s = f.sub(m).div(v.add(1e-5).sqrt()).mul(W[p + 'norm.weight']).add(W[p + 'norm.bias']);
      // tied query = key, unit length: every patch favours patches that look like itself
      const z = dense(s, p + 'zv').reshape([N, 2, 4, 16]).transpose([1, 2, 0, 3]);
      const [K, V] = [0, 1].map(i => z.slice([i, 0, 0, 0], [1, 4, N, 16]).reshape([4, N, 16]));
      const U = K.div(K.square().sum(-1, true).add(1e-6).sqrt()), sharp = W[p + 'logt'].clipByValue(0, 4.6).exp().reshape([4, 1, 1]);
      const A = tf.softmax(tf.matMul(U, U, false, true).mul(sharp));
      if (keep) keep.push(tf.keep(A.mean(0)));
      const y = f.add(tf.matMul(A, V).transpose([1, 0, 2]).reshape([N, 64])).reshape([1, H, Wd, 64]);
      return x.add(conv(tf.depthToSpace(conv(y, p + 'proj'), 4), p + 'expand'));
    }
    return {
      q90: J.q90,
      run(arr, H, Wd, attn) {
        const out = tf.tidy(() => {
          let f = conv(tf.tensor(arr, [1, H, Wd, 1]).sub(MEAN).div(STD), 'head'), b = f, j = 0;
          for (let i = 0; i < 8; i++) {
            b = b.add(conv(tf.relu(conv(b, `body.${i}.block.0`)), `body.${i}.block.2`));
            if (i === 3 || i === 7) b = rc(b, j++, attn);
          }
          f = f.add(conv(b, 'body_conv'));
          const y = tf.sigmoid(conv(tf.relu(tf.depthToSpace(conv(f, 'upsample.0'), 2)), 'tail'));
          const u = tf.depthToSpace(conv(tf.relu(conv(f, 'unc.0')), 'unc.2'), 2).clipByValue(-7, 1).exp().mul(J.q90);
          return [y.reshape([4 * H * Wd]), u.reshape([4 * H * Wd])];
        });
        return Promise.all(out.map(t => t.data())).then(r => { out.forEach(t => t.dispose()); return r; });
      }
    };
  };
})(typeof window === 'undefined' ? globalThis : window);
