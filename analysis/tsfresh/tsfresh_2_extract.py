#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tsfresh_2_extract.py — long 形式から特徴量を抽出する

  tsfresh.extract_features で「試行 × (チャンネル × 特徴量)」の表を作る．
  NaN / ±inf を含む列は impute で埋めずに外す（中央値で埋めた値は信号として正しくないため）．
  外した列は dropped.csv に理由とともに残す．値が 1 種類しかない列は残し，ステップ 3 で tsfresh が除く．

  python analysis/tsfresh_2_extract.py              # tsfresh_config.FC_PARAMS（既定 comprehensive）
  python analysis/tsfresh_2_extract.py --params minimal   # 動作確認用（速い）

出力: out/tsfresh/2_features/
  features.pkl   特徴量の表（index = id）
  dropped.csv    外した列（feature, kind, calculator, reason）
  summary.csv    チャンネル × 特徴量の種類ごとの列の数（残った数・外した数）
"""
import argparse
import time

import numpy as np
import pandas as pd
from tsfresh import extract_features
from tsfresh.feature_extraction import (ComprehensiveFCParameters, EfficientFCParameters,
                                        MinimalFCParameters)

import tsfresh_config as cfg
from tsfresh_common import split_feature_name

PARAMS = {"comprehensive": ComprehensiveFCParameters,
          "efficient": EfficientFCParameters,
          "minimal": MinimalFCParameters}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", choices=PARAMS, default=cfg.FC_PARAMS)
    ap.add_argument("--n-jobs", type=int, default=cfg.N_JOBS)
    args = ap.parse_args()

    src, out = cfg.STEP_DIRS["1_dataset"], cfg.STEP_DIRS["2_features"]
    out.mkdir(parents=True, exist_ok=True)
    long_df = pd.read_pickle(src / "long.pkl")
    n_id, n_kind = long_df.id.nunique(), long_df.kind.nunique()
    print(f"入力: 試行 {n_id} × チャンネル {n_kind}，{len(long_df):,} 行．特徴量の設定: {args.params}")

    t0 = time.time()
    F = extract_features(long_df, column_id="id", column_sort="time", column_kind="kind",
                         column_value="value", default_fc_parameters=PARAMS[args.params](),
                         n_jobs=args.n_jobs, disable_progressbar=False)
    print(f"抽出: {F.shape[1]:,} 列，{time.time() - t0:.0f} s")

    # NaN / inf を含む列を外す
    vals = F.to_numpy(float)
    bad_nan = np.isnan(vals).any(axis=0)
    bad_inf = np.isinf(vals).any(axis=0)
    reason = np.where(bad_nan, "nan", np.where(bad_inf, "inf", ""))
    rows = []
    for col, r in zip(F.columns, reason):
        kind, calc, _ = split_feature_name(col)
        rows.append({"feature": col, "kind": kind, "calculator": calc, "reason": r})
    info = pd.DataFrame(rows)
    dropped = info[info.reason != ""]
    F = F.loc[:, info.reason.to_numpy() == ""]

    F.index.name = "id"
    F.to_pickle(out / "features.pkl")
    dropped.to_csv(out / "dropped.csv", index=False)
    summary = (info.assign(kept=info.reason == "")
               .groupby(["kind", "calculator"]).kept.agg(kept="sum", total="size").reset_index())
    summary["dropped"] = summary.total - summary.kept
    summary.to_csv(out / "summary.csv", index=False)

    n_const = int((F.nunique() <= 1).sum())
    print(f"外した列 {len(dropped):,}（NaN {int(bad_nan.sum())}，inf {int((bad_inf & ~bad_nan).sum())}）"
          f" → 残り {F.shape[1]:,} 列（うち値が 1 種類 {n_const}）")
    if len(dropped):
        print("外した列の多い特徴量:")
        print(dropped.calculator.value_counts().head(8).to_string())
    print(f"保存: {out}")


if __name__ == "__main__":
    main()