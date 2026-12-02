# -*- coding: utf-8 -*-
"""探索: 上手い人と下手な人で，凍結解析から見える違いはあるか（decisions.md 2026-11-30）．

すべて探索的．400 dpi で探し，同じ 9 名の 800 dpi で再現を確かめる．
成績はもう一方の帯域の rms（循環の回避．run_main.perf_table と同じ）．

  X1 協調の補助指標（肩回旋−肘屈曲の相関，相殺指数，PCA の次元，関節ごとの単独の寄与）
  X2 周波数別: 各ターゲット周波数で，手先から写したカーソルの追従ゲイン（|出力 ÷ ターゲット|）と位相，
     および関節の凍結によるゲインの変化（LR_gain）．低い周波数（前半）と高い周波数（後半）に分けて平均
  X3 時間窓別（5 s × 8）: 窓ごとの凍結効果と，ターゲットの速さ（難しさ）への傾き
  X4 被験者内: 試行ごとの凍結効果と，その試行の rms の関係（人と軌道の平均を引く．同じ試行なので循環あり）
  X5 全特徴量の網羅的な順位づけ．最大統計量（max |ρ|）の並べ替えで族全体の誤り率を補正し，上位を 800 dpi で確認
  （fc = 6 Hz の主指標も特徴量に加える．60 Hz の記録で使える高い帯域）

実行: python -m freezing.run_explore_skill
出力: freezing/out/explore_skill/
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import config as C
from . import core
from . import data as D
from . import kinematics as K
from . import metrics as M
from . import run_main as RM
from . import stats as S

OUT = C.OUT / "explore_skill"
WIN_S = 5.0
UNITS_X = {**C.JOINT_UNITS, "hum_rot": [2], "el_flex": [3], "sh_azim": [1], "sh_elev": [0]}
N_PERM_MAX = 20000


# ---------------------------------------------------------------- 周波数
def freq_design(t, band):
    cols, idx = [np.ones_like(t)], {}
    for ax in "xy":
        for n in C.FREQS[band][ax]:
            w = 2 * np.pi * n / C.T
            idx[(ax, n)] = len(cols)
            cols += [np.sin(w * t), np.cos(w * t)]
    X = np.column_stack(cols)
    return np.linalg.pinv(X), idx


def complex_amp(P, idx, sig, ax_i, ax, n):
    c = P @ sig[:, ax_i]
    k = idx[(ax, n)]
    return c[k + 1] - 1j * c[k]          # a sin + b cos = Re[(b − i a) e^{iωt}]


def freq_response(pred, target, t, band):
    """各軸・各周波数の H = 出力 / ターゲット．戻り値 {(ax, n): H}."""
    P, idx = freq_design(t, band)
    out = {}
    for ax_i, ax in enumerate("xy"):
        for n in C.FREQS[band][ax]:
            out[(ax, n)] = complex_amp(P, idx, pred, ax_i, ax, n) / complex_amp(P, idx, target, ax_i, ax, n)
    return out


def split_lo_hi(band):
    lo, hi = [], []
    for ax in "xy":
        ns = C.FREQS[band][ax]
        h = len(ns) // 2
        lo += [(ax, n) for n in ns[:h]]
        hi += [(ax, n) for n in ns[h:]]
    return lo, hi


# ---------------------------------------------------------------- 時間窓
def window_sd(X, k0, k1):
    W = X[k0:k1] - X[k0:k1].mean(0)
    return float(np.sqrt(np.sum(np.mean(W ** 2, axis=0))))


def windows(n, fs=C.FS, win=WIN_S):
    w = int(round(win * fs))
    return [(k, k + w) for k in range(0, n - w + 1, w)]


# ---------------------------------------------------------------- 1 試行
def trial_features(rec, B, opts):
    A, Lraw = K.to_dof(rec.J, B[2])
    L = K.seglen(Lraw, opts.seglen)
    tip_r = K.fk(A, L, B)
    ctx = M.make_context(rec.t, rec.band, tip_r, rec.cursor, rec.target)
    v = K.freeze_values(A, opts.freeze, tip=tip_r)
    f = {}
    ref = M.compute(tip_r, ctx)
    lo, hi = split_lo_hi(rec.band)

    def pred_of(tip):
        return np.column_stack([tip[:, :2], np.ones(len(tip))]) @ ctx.M

    H_r = freq_response(pred_of(tip_r), rec.target, rec.t, rec.band)
    H_c = freq_response(rec.cursor, rec.target, rec.t, rec.band)     # 実測のカーソル（成績の記述）
    for name, keys in [("lo", lo), ("hi", hi)]:
        f[f"cursor_gain_{name}"] = float(np.mean([abs(H_c[k]) for k in keys]))
        f[f"cursor_phase_{name}"] = float(np.degrees(np.mean([np.angle(H_c[k]) for k in keys])))
        f[f"model_gain_{name}"] = float(np.mean([abs(H_r[k]) for k in keys]))

    # 窓
    R = tip_r[:, :2] - ctx.Q @ (ctx.Q.T @ tip_r[:, :2])
    wins = windows(len(tip_r))
    vt = np.gradient(rec.target, 1 / C.FS, axis=0)
    Dspeed = np.array([np.sqrt(np.mean(np.sum(vt[a:b] ** 2, axis=1))) for a, b in wins])
    Dz = (Dspeed - Dspeed.mean()) / Dspeed.std()

    for u, cols in UNITS_X.items():
        tip_s = K.fk(K.freeze(A, cols, v), L, B)
        sm = M.compute(tip_s, ctx)
        for m in ["AMP", "HGT", "REM", "ERR", "ERR_LF", "AMP_u", "AMP_v"]:
            f[f"LR|{u}|{m}"] = M.log_ratio(sm[m], ref[m], m)
        # X2 周波数別のゲインの変化
        H_s = freq_response(pred_of(tip_s), rec.target, rec.t, rec.band)
        for name, keys in [("lo", lo), ("hi", hi)]:
            f[f"gainLR|{u}|{name}"] = float(np.mean([np.log10(abs(H_s[k]) / abs(H_r[k])) for k in keys]))
            f[f"dphase|{u}|{name}"] = float(np.degrees(np.mean([np.angle(H_s[k] / H_r[k]) for k in keys])))
        f[f"gainLR|{u}|hi-lo"] = f[f"gainLR|{u}|hi"] - f[f"gainLR|{u}|lo"]
        # X3 窓
        if u in C.JOINT_UNITS:
            Rs = tip_s[:, :2] - ctx.Q @ (ctx.Q.T @ tip_s[:, :2])
            for m, (Xr, Xs) in {"AMP": (tip_r[:, :2], tip_s[:, :2]), "HGT": (tip_r[:, 2:], tip_s[:, 2:]),
                                "REM": (R, Rs)}.items():
                lr = np.array([np.log10(max(window_sd(Xs, a, b), 0.1) / max(window_sd(Xr, a, b), 0.1))
                               for a, b in wins])
                f[f"winslope|{u}|{m}"] = float(np.polyfit(Dz, lr, 1)[0])
                f[f"winsd|{u}|{m}"] = float(lr.std(ddof=1))
    return f


def collect(dpi, fc=C.FC):
    opts = core.Opts(dpi=dpi, fc=fc)
    rows = []
    for sess in D.sessions(dpi):
        recs, B, _ = core.load_session(sess, opts)
        for rec in recs:
            A, Lr = K.to_dof(rec.J, B[2])
            row = dict(person=sess.person, band=rec.band, seed=rec.seed, trial=rec.dir.name, **rec.perf)
            row.update(trial_features(rec, B, opts))
            # X1
            L = K.seglen(Lr)
            v = K.freeze_values(A)
            row.update({f"coord|{k}": val for k, val in
                        M.coordination(A, L, B, K.fk, K.joint_alone, v, K.fk(A, L, B)).items()})
            rows.append(row)
    return pd.DataFrame(rows)


def add_fc6(df, dpi):
    """fc = 6 Hz の主指標の LR（60 Hz の記録で使える高い帯域）を特徴量に足す."""
    eff, *_ = core.run(core.Opts(dpi=dpi, fc=6.0), verbose=False)
    eff = eff[(eff.unit_type == "joint") & eff.metric.isin(["AMP", "HGT", "REM", "ERR"])]
    w = eff.pivot_table(index=["person", "band", "seed"], columns=["unit", "metric"], values="LR")
    w.columns = [f"fc6LR|{u}|{m}" for u, m in w.columns]
    return df.merge(w.reset_index(), on=["person", "band", "seed"])


# ---------------------------------------------------------------- 被験者単位の表
def subject_table(trials):
    feats = [c for c in trials.columns if "|" in c or c.startswith(("cursor_", "model_"))]
    s = trials.groupby(["person", "band"])[feats + ["rms", "remnant"]].mean().reset_index()
    perf = RM.perf_table(trials)   # rms・remnant の列から作る
    s = s.merge(perf[["person", "band", "rms_other", "remnant_other", "top", "group"]], on=["person", "band"])
    return s, feats


def screen(subj, feats, n_perm=N_PERM_MAX, seed=C.RNG_SEED):
    """帯域ごとに全特徴量 × rms_other の Spearman．max |ρ| の並べ替えで族全体を補正（帯域 × 特徴量 = 1 族）."""
    rng = np.random.default_rng(seed)
    persons = sorted(subj.person.unique())
    perms = np.array([rng.permutation(len(persons)) for _ in range(n_perm)])
    rows, null_max = [], np.zeros(n_perm)
    for band in C.BANDS:
        g = subj[subj.band == band].set_index("person").loc[persons]
        y = rankdata(g.rms_other)
        y = (y - y.mean()) / np.sqrt(np.sum((y - y.mean()) ** 2))
        F = np.column_stack([rankdata(g[f]) for f in feats])
        F = (F - F.mean(0)) / np.sqrt(np.sum((F - F.mean(0)) ** 2, axis=0)).clip(1e-12)
        rho = y @ F
        null = np.abs(y[perms] @ F)            # (n_perm, n_feat)
        null_max = np.maximum(null_max, null.max(1))
        p_single = (np.sum(null >= np.abs(rho) - 1e-12, axis=0) + 1) / (n_perm + 1)
        for f, r, p in zip(feats, rho, p_single):
            rows.append(dict(band=band, feature=f, rho=r, p_perm=p))
    t = pd.DataFrame(rows)
    t["p_maxT"] = [(np.sum(null_max >= abs(r) - 1e-12) + 1) / (n_perm + 1) for r in t.rho]
    t["n_tests"] = len(t)
    return t.sort_values("p_perm")


def within_subject(trials, feats_sel):
    """X4: 人 × 帯域の平均と，帯域 × seed（同じ軌道）の平均を引いた試行の値どうしの Spearman.

    並べ替えは人 × 帯域の中で rms をシャッフル（10,000 回）．同じ試行から作るので循環がある."""
    rng = np.random.default_rng(C.RNG_SEED)
    d = trials.copy()
    rows = []
    for f in feats_sel + ["rms"]:
        d[f + "_c"] = d[f] - d.groupby(["person", "band"])[f].transform("mean")
        d[f + "_c"] -= d.groupby(["band", "seed"])[f + "_c"].transform("mean")
    blocks = [d.index.get_indexer(b) for b in d.groupby(["person", "band"]).groups.values()]
    y = d["rms_c"].to_numpy()
    for f in feats_sel:
        x = d[f + "_c"].to_numpy()
        ok = np.isfinite(x)
        r = np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1]
        null = []
        for _ in range(10000):
            yp = y.copy()
            for b in blocks:
                yp[b] = y[rng.permutation(b)]
            null.append(np.corrcoef(rankdata(x[ok]), rankdata(yp[ok]))[0, 1])
        null = np.abs(np.asarray(null))
        rows.append(dict(feature=f, rho_within=r, p_perm=(np.sum(null >= abs(r)) + 1) / 10001))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for dpi in [C.DPI_MAIN, C.DPI_SENS]:
        print(f"{dpi} dpi の特徴量を計算")
        tr = add_fc6(collect(dpi), dpi)
        tr.to_csv(OUT / f"trial_features_{dpi}.csv", index=False)
        subj, feats = subject_table(tr)
        subj.to_csv(OUT / f"subject_features_{dpi}.csv", index=False)
        res[dpi] = (tr, subj, feats)

    tr4, s4, feats = res[C.DPI_MAIN]
    tr8, s8, _ = res[C.DPI_SENS]
    print("X5 網羅的な順位づけ（400 dpi）")
    scr4 = screen(s4, feats)
    scr8 = screen(s8, feats).rename(columns={"rho": "rho_800", "p_perm": "p_perm_800", "p_maxT": "p_maxT_800"})
    scr = scr4.merge(scr8[["band", "feature", "rho_800", "p_perm_800"]], on=["band", "feature"])
    scr["same_sign_800"] = np.sign(scr.rho) == np.sign(scr.rho_800)
    scr.to_csv(OUT / "x5_screen.csv", index=False)
    top = scr.sort_values("p_perm").head(30)
    print(top[["band", "feature", "rho", "p_perm", "p_maxT", "rho_800", "p_perm_800"]].round(3).to_string())

    # 両帯域で同じ向き，かつ 800 dpi でも同じ向きの特徴量（再現の強さで並べる）
    w = scr.pivot_table(index="feature", columns="band", values=["rho", "rho_800"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w["consistent"] = (np.sign(w.rho_slow) == np.sign(w.rho_fast)) & (np.sign(w.rho_slow) == np.sign(w.rho_800_slow)) \
        & (np.sign(w.rho_slow) == np.sign(w.rho_800_fast))
    w["min_abs"] = w[["rho_slow", "rho_fast", "rho_800_slow", "rho_800_fast"]].abs().min(axis=1)
    w = w.sort_values("min_abs", ascending=False)
    w.to_csv(OUT / "x5_consistency.csv")
    print(w[w.consistent].head(20).round(2).to_string())

    # X4 被験者内（主指標の関節単位）
    sel = [f"LR|{u}|{m}" for u in C.JOINT_UNITS for m in ["AMP", "HGT", "REM", "ERR"]] + \
          [f"gainLR|{u}|hi" for u in C.JOINT_UNITS]
    x4 = within_subject(tr4, sel)
    x4_8 = within_subject(tr8, sel).rename(columns={"rho_within": "rho_within_800", "p_perm": "p_perm_800"})
    x4 = x4.merge(x4_8, on="feature")
    x4.to_csv(OUT / "x4_within_subject.csv", index=False)
    print(x4.round(3).to_string())


if __name__ == "__main__":
    main()
