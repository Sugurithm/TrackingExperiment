# -*- coding: utf-8 -*-
"""探索（run_explore_skill と x6・x7）の図．実行: python -m freezing.make_figures_explore"""
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import pandas as pd               # noqa: E402

from . import config as C         # noqa: E402
from .make_figures import save, GROUP_COLOR   # noqa: E402,F401  （フォント設定も読み込まれる）

O = C.OUT / "explore_skill"
FEATS = [("gainLR|sh_elev|hi", "肩の仰角を凍結したときの\n高周波の追従ゲインの変化（LR）"),
         ("LR|sh_elev|ERR", "肩の仰角を凍結したときの\n追従誤差 ERR の変化（LR）"),
         ("target_frac_sh_elev", "肩の仰角の分散のうち\nターゲット周波数の割合"),
         ("dphase|wrist|hi", "手首を凍結したときの\n高周波の位相の変化 [deg]")]


def main():
    x6 = pd.read_csv(O / "x6_sh_elev_trials.csv")
    fig, axs = plt.subplots(len(FEATS), 4, figsize=(12, 11))
    for c, (dpi, band) in enumerate([(400, "slow"), (400, "fast"), (800, "slow"), (800, "fast")]):
        s = pd.read_csv(O / f"subject_features_{dpi}.csv")
        m = x6[x6.dpi == dpi].groupby(["person", "band"])[["target_frac_sh_elev"]].mean().reset_index()
        s = s.merge(m, on=["person", "band"])
        g = s[s.band == band]
        for r, (f, lab) in enumerate(FEATS):
            ax = axs[r, c]
            for grp in ["FPS", "nonFPS"]:
                h = g[g.group == grp]
                ax.scatter(h.rms_other, h[f], s=30, color=GROUP_COLOR[grp], edgecolor="white", linewidth=0.6,
                           label=grp)
            for _, row in g.iterrows():
                ax.annotate(row.person, (row.rms_other, row[f]), fontsize=7, xytext=(3, 2),
                            textcoords="offset points", color="#555555")
            rho = g[["rms_other", f]].corr(method="spearman").iloc[0, 1]
            ax.set_title(f"{dpi} dpi・{band}  ρ = {rho:+.2f}", fontsize=9)
            if c == 0:
                ax.set_ylabel(lab, fontsize=8)
            if r == len(FEATS) - 1:
                ax.set_xlabel("rms（もう一方の帯域）[画面 cm]  右ほど下手")
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            if r == 0 and c == 0:
                ax.legend(fontsize=8, frameon=False)
    fig.suptitle("図 7（探索）4 条件で同じ向きに成績と関係した特徴量．単独では p ≈ 0.01〜0.07，125 特徴量の補正後は非有意")
    save(fig, "fig7_explore_skill.png")


if __name__ == "__main__":
    main()
