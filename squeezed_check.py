# Embezzling squeezed light with one photon per mode, mu_j = 2^-j, S = 2 ln 2.
# For any state of rank n the overlap is sum_r sqrt(p_r q_r) with the products q in decreasing order. Every number printed under
# "states" and "blocks" is the error of an actual state, so it is an upper bound for the smallest error.
# "states", up to 16 ebits: the overlap is a quadratic form in sqrt(p) once the order of the products is fixed.
#   Repeat: order the products, multiply by the symmetrised form, sort.
# "blocks", up to 640 ebits: p is constant on blocks of ranks, 16 blocks for each factor 2, with the shape sin^2 in ln r divided by r.
#   The products then come in groups of equal numbers, and the overlap is summed over the common pieces of the two partitions.
#   The free ends a, b of the sine are found by a search. Letters after the 60th are left out, which only lowers the overlap.
# "density": the same shape with real ranks, as in bessel_check.py, for comparison.
import math, sys
import numpy as np
from bessel_check import best

S = 2 * math.log(2)


def iterate(bits):
    n = 2 ** bits; J = bits + 12; i = np.arange(1, n + 1); L = math.log(n)
    x = np.sin(math.pi * (np.log(i) + 1) / (L + 2)) / np.sqrt(i); x = np.sort(np.abs(x))[::-1]; x /= np.linalg.norm(x)
    s = 2.0 ** (-np.arange(1, J + 1) / 2); top = 0.0; still = 0
    for _ in range(4000):
        y = np.outer(s, x).ravel()
        k = np.argpartition(-y, n - 1)[:n]; k = k[np.argsort(-y[k], kind="stable")]
        F = float(x @ y[k])
        still = still + 1 if F < top + 1e-11 else 0
        top = max(top, F)
        if still > 20: break
        z = y[k] + np.bincount(k % n, weights=x * s[k // n], minlength=n)
        x = np.sort(z)[::-1]; x /= np.linalg.norm(x)
    return top


def pieces(lp, M, J=30):                  # lp = ln p on blocks of M equal entries, both in the order of decreasing p
    N = np.cumsum(M); n = N[-1]; j = np.arange(1, J + 1); B = len(M)
    lq = (lp[None, :] - j[:, None] * math.log(2)).ravel(); k = np.argsort(-lq, kind="stable"); Q = np.cumsum(np.tile(M, J)[k])
    cut = np.unique(np.concatenate((N, Q[Q < n]))); left = np.concatenate(([0.0], cut[:-1]))
    r = np.searchsorted(N, cut); c = k[np.searchsorted(Q, cut)]
    return np.log(cut - left), r, c % B, (c // B + 1) * math.log(2)    # ln size, block of p, block and letter of the product


def ranks(bits, per):
    R = sorted({(2 ** (g // per) * int(2 ** (g % per / per + 60))) >> 60 for g in range(bits * per + 1)}); P = [0] + R[:-1]
    return np.array([float(b - a) for a, b in zip(P, R)]), np.array([(math.log(a + 1) + math.log(b)) / 2 for a, b in zip(P, R)])


def shape(M, x, L, a, b):
    lp = np.sort(2 * np.log(np.sin(math.pi * (x + a) / (L + a + b))) - x)[::-1]
    return lp - np.log(np.sum(np.exp(np.log(M) + lp)))


def error(lp, M):
    s, r, i, c = pieces(lp, M); return 1 - float(np.exp(s + (lp[r] + lp[i] - c) / 2).sum())


def blocks(bits):
    L = bits * math.log(2); M, x = ranks(bits, 16); err = lambda a, b: error(shape(M, x, L, a, b), M)
    a, b, h = 8.0, 1.0, 4.0; f = err(a, b)
    while h > 0.1:
        moved = False
        for da, db in ((h, 0), (-h, 0), (0, h), (0, -h)):
            if a + da < 0.1 or b + db < 0.1: continue
            g = err(a + da, b + db)
            if g < f * (1 - 1e-4): f, a, b, moved = g, a + da, b + db, True
        h = min(2 * h, 32.0) if moved else h / 2
    out = [f]
    for per in (64, 256):
        if bits * per <= 82000: M, x = ranks(bits, per); out.append(error(shape(M, x, L, a, b), M))
    return out, a, b


def improve(bits, per, steps):            # start with the sine, then apply the form for the current order and sort
    M, x = ranks(bits, per); L = bits * math.log(2); lp = shape(M, x, L, 10.0, 1.0); top = 1.0; lM = np.log(M)
    for _ in range(steps):
        s, r, i, c = pieces(lp, M); top = min(top, 1 - float(np.exp(s + (lp[r] + lp[i] - c) / 2).sum()))
        z = np.bincount(r, np.exp(s - lM[r] + (lp[i] - c + lM[r]) / 2), len(M)) + np.bincount(i, np.exp(s - lM[i] + (lp[r] - c + lM[i]) / 2), len(M))
        lp = np.sort(2 * np.log(z) - lM)[::-1]; lp -= np.log(np.sum(np.exp(lM + lp)))
    return top


if __name__ == "__main__":
    parts = sys.argv[1:] or ["states", "blocks", "improve", "density"]
    for bits in range(1, 17) if "states" in parts else ():
        F = iterate(bits); L = bits * math.log(2)
        print("ebits %d 1-F %.5f scaled %.4f" % (bits, 1 - F, 2 * L * L * (1 - F) / S ** 2), flush=True)
    for bits in (16, 40, 80, 160, 320, 640) if "blocks" in parts else ():
        out, a, b = blocks(bits); L = bits * math.log(2); u = 2 * L * L / S ** 2
        print("blocks: ebits %d scaled %s a %.2f b %.2f" % (bits, " ".join("%.4f" % (u * f) for f in out), a, b), flush=True)
    for bits, per, steps in ((10, 64, 400), (16, 16, 600), (16, 64, 600), (20, 64, 800), (40, 64, 1500)) if "improve" in parts else ():
        f = improve(bits, per, steps); L = bits * math.log(2)
        print("improve: ebits %d per %d 1-F %.6f scaled %.4f" % (bits, per, f, 2 * L * L * f / S ** 2), flush=True)
    for bits in (10, 16, 20, 40, 80, 160, 320, 640) if "density" in parts else ():
        d = math.log(2) / 14; w = [(j * math.log(2), 2.0 ** -j) for j in range(1, 60)]
        f, a, b, l = best(bits * math.log(2), 0.5, w, d, 0.1)
        print("density: ebits %d scaled %.4f a %.2f b %.2f ln n %.3f" % (bits, 2 * f / S ** 2, a, b, l), flush=True)
