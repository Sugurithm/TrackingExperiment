# -*- coding: utf-8 -*-
"""フリージング解析の設定（値を変えるときはここだけを直す）．

定義の根拠は 02_definitions.md（D 番号をコメントに付ける）．
既存のプログラムは改変せず，import して使う．そのために sys.path に次を足す:
  analysis/          utilities.py，analysis_config.py
  analysis/tsfresh/  tsfresh_common.py（load_joints_fixed，targets_y）
  experiment/lib/    angles.py（dof6，from_dof）
  リポジトリ直下     tasks/task_config.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent          # このパッケージ（analysis/freezing/）
# リポジトリ直下 = recordings/ と tasks/ があるところ．パッケージを移動しても動くように上へたどって探す
ROOT = next(p for p in HERE.parents if (p / "recordings").is_dir() and (p / "tasks").is_dir())
for p in [ROOT / "analysis", ROOT / "analysis" / "tsfresh", ROOT / "experiment" / "lib", ROOT]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import analysis_config as _acfg                 # noqa: E402
from tasks.task_config import CFG as TASK_CFG   # noqa: E402

OUT = HERE / "out"

# ---------- 対象（D1） ----------
SESSIONS = _acfg.SESSIONS          # 9 名．dir は 400 dpi
ATTEMPT = "last"
DPI_MAIN = 400
DPI_SENS = 800                     # 感度解析（判定に使わない）
BANDS = ["slow", "fast"]
SEEDS = [1, 2, 3]
STATIC_TRIAL = "trial_00_static_pre"
STATIC_T = 10.0
GROUP_OF = {e["person"]: e["group"] for e in SESSIONS}
DATE_OF = {e["person"]: e["dir"].split("_")[-2] for e in SESSIONS}

# ---------- 前処理（D2） ----------
T = TASK_CFG["trial_s"]            # 40 s
FS = 60.0
FC = 3.0
FC_SENS = [2.0, 3.0, 5.0]
FREQS = TASK_CFG["bands"]          # {"slow": {"x": [...], "y": [...]}, ...}
JOINTS = ["shoulder", "elbow", "wrist", "wrist_pose", "mcp3"]
HAND_MODEL_POINTS = ["wrist", "mcp3"]   # 遅れ補正でずらす点（hand モデル）
LAG_SEARCH_S = 0.15

# ---------- 凍結（D7，D8） ----------
DOF = ["sh_elev", "sh_azim", "hum_rot", "el_flex", "wr_flex", "wr_dev"]
JOINT_UNITS = {"shoulder": [0, 1, 2], "elbow": [3], "wrist": [4, 5]}
DOF_UNITS = {d: [i] for i, d in enumerate(DOF)}
UNITS = {**JOINT_UNITS, **DOF_UNITS}
FREEZE_METHODS = ["mean", "median", "first5s", "midstroke"]
FREEZE_MAIN = "mean"
FIRST_S = 5.0

# ---------- セグメント長（D6） ----------
SEGLEN_MAIN = "fixed"              # "fixed" = 試行の中央値，"actual" = 毎フレーム

# ---------- 指標（D10〜D16） ----------
METRICS = ["AMP", "AMP_u", "AMP_v", "HGT", "REM", "ERR", "ERR_LF"]
METRICS_MAIN = ["AMP", "HGT", "REM", "ERR"]
FLOOR = {"AMP": 0.1, "AMP_u": 0.1, "AMP_v": 0.1, "HGT": 0.1, "REM": 0.1, "ERR": 0.01, "ERR_LF": 0.01}
UNIT_OF = {"AMP": "mm", "AMP_u": "mm", "AMP_v": "mm", "HGT": "mm", "REM": "mm", "ERR": "cm", "ERR_LF": "cm"}
LAGFREE_MAX_S = 0.5

# ---------- 統計 ----------
N_BOOT = 10000
RNG_SEED = 20261129
ALPHA = 0.05

# ---------- 検証 ----------
N_SHIFT = 50                       # V4: 試行あたりの巡回シフトの回数
MIN_SHIFT_S = 2.0
COMMON_ERR_SD = [0.0, 2.0, 4.0, 8.0, 15.0]   # 共通誤差のシミュレーション [mm]
