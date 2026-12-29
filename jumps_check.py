# Target: one letter of weight 1-p and M equal letters of total weight p. Shared state of rank n = M^k.
# State: p_i = G(ln i)/i with G = h_0 = 1, h_1, ..., h_{k-1} on the k pieces of length ln M (then normalised).
# The number of products above a value v is N(v/(1-p)) + M floor(N(v M/p)), where N counts the p_i above v.
# The error is half the squared distance of the ordered square roots, including the products beyond rank n.
# h_j = 2^-j p^((2^j - 1)/2^(k-1)) minimises the leading terms p^2 h_{j-1}^2/(8 h_j) and p h_{k-1}/2; their sum is p^(2-2^(1-k))/2.
# The ends of the pieces cost a part of order 1/ln M, for k = 3 also of order p^(-1/2) ln(1/p)/ln M.
import math
import numpy as np


def error(p, lnM, h):
    k = len(h); near = np.concatenate([np.arange(0, 40, 0.01), np.arange(40, lnM / 2, lnM / 2000)])          # small cells near the ends of the pieces
    edges = np.unique(np.concatenate([np.concatenate([m * lnM + near, (m + 1) * lnM - near]) for m in range(k)] + [[lnM / 2 + m * lnM for m in range(k)]]))
    dx = np.diff(edges); x = (edges[1:] + edges[:-1]) / 2; keep = dx > 1e-9; dx, x = dx[keep], x[keep]; L = k * lnM
    lg = np.log(np.array(h))[np.minimum((x / lnM).astype(int), k - 1)]; tau = x - lg                         # -ln of the value at rank e^x, increasing
    rare = lnM + math.log(1 / p); t = np.sort(np.concatenate([tau - math.log(1 - p), tau + rare]))

    def lnN(s):                                                                                             # ln of the number of p_i with -ln p_i < s
        y = np.interp(s, tau, x); y = np.where(s < tau[0], np.where(s < tau[0] - dx[0] / 2, -np.inf, x[0] + s - tau[0]), y)
        return np.where(s > tau[-1], np.minimum(L, x[-1] + s - tau[-1]), y)
    a = lnN(t + math.log(1 - p)); b = lnN(t - rare); small = b < 12
    f = np.floor(np.exp(b[small]) + 1e-9); b[small] = np.where(f > 0, np.log(np.maximum(f, 1)), -np.inf)
    y = np.maximum.accumulate(np.logaddexp(a, b + lnM)); ok = np.isfinite(y)
    tq = np.interp(x, y[ok], t[ok]); G = np.exp(lg); inside = np.sum((np.sqrt(G) - np.exp((x - tq) / 2)) ** 2 * dx)
    return (inside + p * h[-1] * lnM) / 2 / (h[0] * lnM)                                                    # rare products of the last piece have ranks above n


for lnM in (200.0, 2000.0, 20000.0):
    for k in (1, 2, 3):
        for p in (1e-2, 1e-3, 1e-4, 1e-5):
            h = [2.0 ** -j * p ** ((2 ** j - 1) / 2.0 ** (k - 1)) for j in range(k)]; b = error(p, lnM, h); e = 2 - 2.0 ** (1 - k)
            print("ln M %g k %d p %.0e error %.4e error/p^%.2f %.4f" % (lnM, k, p, b, e, b / p ** e), flush=True)
