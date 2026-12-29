# Random tests of the inequalities behind Theorem 2 (numpy). Prints the worst ratio of the two sides; it has to be at most 1.
import math, os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

R = np.random.default_rng(1)


def target():
    a = R.dirichlet(np.ones(R.integers(2, 5))); w = 10 ** R.uniform(-3, -0.3); M = int(R.integers(1, 60)); b = np.full(M, w / M)
    if R.random() < 0.5: b = np.concatenate([b, np.full(int(R.integers(1, 40)), w * 0.1)]); b *= w / b.sum()
    return np.sort(np.concatenate([a * (1 - w), b]))[::-1]


def words():
    worst = [0.0, 0.0]
    for _ in range(1500):
        mu = target(); n = int(R.integers(2, 400)); i = np.arange(1, n + 1)
        p = i ** -R.uniform(0.3, 1.5) * np.exp(-R.uniform(0, 3) * i / n) * np.where(i <= R.integers(1, n + 1), 1, R.uniform(0.001, 1)); p = np.sort(p)[::-1]; p /= p.sum()
        q = np.sort(np.outer(p, mu).ravel())[::-1]; P = np.concatenate([[0], np.cumsum(p)]); Q = np.cumsum(q); d = 2 * (1 - np.sum(np.sqrt(p * q[:n])))
        c = -np.log(mu)
        for u in np.unique(c) - 1e-12:
            w = mu[c >= u].sum(); M = math.floor(w * math.exp(u) + 1e-9)
            if M < 1: continue
            worst[0] = max(worst[0], np.max(Q[:n] / ((1 - w) * P[i] + w * P[-(-i // M)])))
            k = 1
            while M ** k < n and k < 8: k += 1
            if M ** k >= n: worst[1] = max(worst[1], 1 / (k * k * w ** -(2 - 2.0 ** (1 - k)) + (1 - math.sqrt(mu[0])) ** -2) / d)
    print("ordered products: %.6f   bound for the error: %.6f" % tuple(worst))


def ground(V, S, h):
    N = len(V) - 1; A = np.diag(V[:N] + 2 * S * S / h / h) - np.diag(np.full(N - 1, S * S / h / h), 1) - np.diag(np.full(N - 1, S * S / h / h), -1)
    e, U = np.linalg.eigh(A); return e[0], np.abs(U[:, 0]) / math.sqrt(h)


def state():
    N = 160; w = [0.0] * 6
    for _ in range(100):
        S = 10 ** R.uniform(-1, 1); Y = 10 ** R.uniform(0, 2); h = Y / N; x = np.arange(1, N) * h
        cuts = np.sort(R.uniform(0, Y, R.integers(1, 6))); lev = np.sort(10 ** R.uniform(-3, 3, len(cuts))) * S * S / Y ** 2 * 10
        V = np.zeros(N); 
        for a, b in zip(cuts, lev): V[x.searchsorted(a):] = b
        lam, u = ground(V, S, h); m = u.max(); g = np.diff(np.concatenate([[0], u, [0]])) / h
        w[0] = max(w[0], np.max(np.abs(g)) * S / math.sqrt(lam) / m); w[1] = max(w[1], m * m * S / math.sqrt(lam)); w[2] = max(w[2], m * u.sum() * h / 2)
        for a in (0.02, 0.05, 0.1): w[3] = max(w[3], (1 - 6 * a) / (np.sum(np.maximum(u - a * m, 0) ** 2) * h))
        for eta in (0.03, 0.08, 0.15):
            r = int(eta * S / math.sqrt(lam) / h)
            if r: w[4] = max(w[4], ground(V[r:], S, h)[0] * (1 - 6 * eta) / lam)
        for t in (100.0, 1000.0, 10000.0):
            z = t * lam; e = math.sqrt(2 * math.sqrt(t) / (t - 1)); w[5] = max(w[5], lam * (1 - 6 * e) / ground(np.minimum(V, z), S, h)[0])
    print("slope %.4f  maximum %.4f  mean %.4f  cut %.4f  shorter interval %.4f  lower wall %.4f" % tuple(w))


words(); state()
