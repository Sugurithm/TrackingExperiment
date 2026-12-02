# -*- coding: utf-8 -*-
"""統計（正確な並べ替え検定，ブートストラップ，多重比較）．

解析単位は被験者（n = 9）．どの検定も正確な（全列挙の）並べ替えで p を出す．
"""
import itertools
from functools import lru_cache

import numpy as np
from scipy.stats import rankdata

from . import config as C


def signflip_test(x):
    """平均 = 0 の両側検定（符号反転の全列挙）．p = #{|平均*| ≥ |平均|} / 2^n."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan
    S = np.array(list(itertools.product([1, -1], repeat=n)))
    m = (S * x).mean(1)
    return float(np.mean(np.abs(m) >= abs(x.mean()) - 1e-12))


@lru_cache(maxsize=4)
def _perms(n):
    return np.array(list(itertools.permutations(range(n))), dtype=np.int8)


def spearman_perm(x, y):
    """Spearman ρ と正確な並べ替えの両側 p（n! 通り）."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    rx, ry = rankdata(x), rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2))
    rho = float(np.sum(rx * ry) / den)
    if n > 9:
        raise ValueError("正確な並べ替えは n ≤ 9 で使う")
    P = _perms(n)
    null = (ry[P] * rx).sum(1) / den
    p = float(np.mean(np.abs(null) >= abs(rho) - 1e-12))
    return rho, p


def label_perm_test(x, is_a):
    """2 群の平均の差（a − b）と正確な並べ替えの両側 p（C(n, n_a) 通り）."""
    x = np.asarray(x, float)
    is_a = np.asarray(is_a, bool)
    n, na = len(x), int(is_a.sum())
    diff = x[is_a].mean() - x[~is_a].mean()
    null = []
    for comb in itertools.combinations(range(n), na):
        m = np.zeros(n, bool)
        m[list(comb)] = True
        null.append(x[m].mean() - x[~m].mean())
    null = np.asarray(null)
    return float(diff), float(np.mean(np.abs(null) >= abs(diff) - 1e-12))


def boot_ci_mean(x, n_boot=C.N_BOOT, seed=C.RNG_SEED):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return tuple(float(v) for v in np.percentile(b, [2.5, 97.5]))


def boot_ci_diff(x, is_a, n_boot=C.N_BOOT, seed=C.RNG_SEED):
    x = np.asarray(x, float)
    is_a = np.asarray(is_a, bool)
    a, b = x[is_a], x[~is_a]
    rng = np.random.default_rng(seed)
    d = (a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)
         - b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1))
    return tuple(float(v) for v in np.percentile(d, [2.5, 97.5]))


def holm(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    m = len(q)
    order = np.argsort(q)
    adj = np.empty(m)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, (m - i) * q[k])
        adj[k] = min(1.0, run)
    out[ok] = adj
    return out


def mdc95(sd_within):
    return 1.96 * np.sqrt(2) * sd_within
