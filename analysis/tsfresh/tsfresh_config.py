# -*- coding: utf-8 -*-
"""tsfresh_*.py の設定（ここだけを編集する）

計画: プロジェクトの claude/tsfresh_plan.md（2026-11-25 決定）
  網羅的に「成績と少し関係がありそうな特徴量」を探す．結果は候補であって結論ではない．

流れ（上から順に実行する．各ステップは前のステップの出力を読む）
  tsfresh_1_dataset.py  関節座標 → long 形式，試行の一覧（meta），目的変数（y）
  tsfresh_2_extract.py  long 形式 → 特徴量の表（試行 × 約 11,700）
  tsfresh_3_explore.py  探索（seed 1・2）：順位付けと候補の選択
  tsfresh_4_confirm.py  確認（seed 3）：候補だけを検定
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent   # analysis/tsfresh
ROOT = HERE.parents[1]                    # リポジトリ直下（セッション相対パスの基準）
sys.path[:0] = [str(HERE.parent), str(ROOT)]

import analysis_config as _acfg
from tasks.task_config import CFG as TASK_CFG

# ---------- 対象の試行 ----------
SESSIONS = _acfg.SESSIONS        # 参加者の一覧は analysis_config と共通
ATTEMPT = "last"                 # やり直した試行は最後のものを使う
DPI = 400                        # この dpi のセッションだけを使う（フォルダ名の数字）
EXPLORE_SEEDS = [1, 2]           # 探索に使う seed
CONFIRM_SEEDS = [3]              # 確認に使う seed

# ---------- 前処理 ----------
T = TASK_CFG["trial_s"]          # 解析区間の長さ [s]（40）
FS = 60.0                        # 共通グリッドのサンプリング周波数 [Hz]．全試行で 2400 点にそろえる
FC = 3.0                         # 関節座標のローパス [Hz]
JOINTS = ["shoulder", "elbow", "wrist", "wrist_pose", "mcp3"]   # rs_joints.npz の names から使うもの
AXES = "XYZ"                     # カメラ座標の 3 軸．kind 名は "wrist_X" のように付ける（"__" は使わない）
MAX_GAP_S = 0.5                  # 関節の欠損がこれより長く続く試行は警告する [s]（補間はする）

# ---------- 特徴量 ----------
# "comprehensive"（全部，約 780 / チャンネル）/ "efficient"（重いものを除く）/ "minimal"（動作確認用）
FC_PARAMS = "comprehensive"
N_JOBS = 4                       # 特徴抽出の並列数

# ---------- 目的変数 ----------
Y_MAIN = ["rms", "remnant"]      # 主
Y_SUB = ["rem_x", "rem_y"]       # 補助（同時に出す）

# ---------- 探索・確認 ----------
N_CANDIDATES = 10                # y ごとに確認へ送る候補の数
COMPANION_R = 0.9                # すでに選んだ候補とこれ以上相関する特徴量は「仲間」として飛ばす
FDR_LEVEL = 0.05                 # BH 法の FDR（探索では参考，確認では判定に使う）

# ---------- 出力 ----------
OUT_DIR = HERE / _acfg.OUT / "tsfresh"
STEP_DIRS = {k: OUT_DIR / k for k in ["1_dataset", "2_features", "3_explore", "4_confirm"]}