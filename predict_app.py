# /// script
# dependencies = [
#  "pandas",
#  "pyarrow",
#  "polars",
#  "scikit-learn",
#  "fastexcel",
#  "streamlit",
#  "altair",
#  "requests"
# ]
# ///

from collections import defaultdict
from datetime import datetime, date
from zoneinfo import ZoneInfo
from pathlib import Path
from io import BytesIO
import traceback
import json
import html
import time

import numpy as np
import pandas as pd
import polars as pl
import streamlit as st
import altair as alt
import requests

alt.data_transformers.disable_max_rows()

from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_curve,
    precision_recall_curve,
    auc,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC


# ----------------------------
# Defaults
# ----------------------------
TEST_SIZE_DEFAULT = 0.3  # 70/30
OST_VISIBLE_AT_DEFAULT = "ZI"
SPLIT_MODE_DEFAULT = "time"
HORIZON_STEPS_DEFAULT = None
HISTORY_PATH = Path("output") / "history.json"


def ddl():
    return defaultdict(list)


# -------------------------------------------------------
# Optional: official max points per subject
# -------------------------------------------------------
MAX_POINTS: dict[str, dict[str, float]] = {}


# ----------------------------
# Step -> human label helpers
# ----------------------------
def step_label(step: int) -> str:
    """
    step 0..11: sem1..sem4, phases MI/ZI/ROK
      step = sem_global*3 + idx, sem_global=0..3
    step 12..27: sem5..sem20 (sem_global=4..19), phase is effectively ROK
      step = 12 + (sem_global - 4)
    """
    step = int(step)

    if 0 <= step <= 11:
        sem_global = step // 3           # 0..3
        phase_idx = step % 3             # 0..2
        phase = {0: "MI", 1: "ZI", 2: "ROK"}[phase_idx]
        sem_real = sem_global + 1        # sem1..sem4
        return f"sem{sem_real}_{phase}"

    if 12 <= step <= 27:
        sem_global = 4 + (step - 12)     # 4..19
        sem_real = sem_global + 1        # sem5..sem20
        return f"sem{sem_real}_ROK"

    return f"step{step}"


def step_file_label(step: int) -> str:
    """Label safe for filenames."""
    return step_label(step).replace("/", "_").replace(" ", "_")


# ----------------------------
# Plot ROC/PR
# ----------------------------
def plot_curves(y_true, y_scores, step, model_name):
    y_true = np.asarray(y_true).astype(int)
    y_scores = np.asarray(y_scores).astype(float)

    if y_scores.size == 0 or y_true.size == 0:
        return None, None
    if np.any(np.isnan(y_scores)) or np.any(np.isinf(y_scores)):
        return None, None
    if len(np.unique(y_true)) < 2:
        return None, None
    if np.min(y_scores) == np.max(y_scores):
        return None, None

    lab = step_label(step)

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    roc_df = pd.DataFrame({"fpr": fpr, "tpr": tpr})
    roc_base = alt.Chart(roc_df).mark_line().encode(
        x=alt.X("fpr:Q", title="False Positive Rate"),
        y=alt.Y("tpr:Q", title="True Positive Rate"),
    )
    diag_df = pd.DataFrame({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]})
    roc_diag = alt.Chart(diag_df).mark_line(strokeDash=[4, 4], color="gray").encode(
        x="fpr:Q", y="tpr:Q"
    )
    roc_chart = (roc_base + roc_diag).properties(
        title=f"{model_name} - ROC ({lab}) | AUC = {roc_auc:.3f}"
    )

    prec, rec, _ = precision_recall_curve(y_true, y_scores)
    pr_df = pd.DataFrame({"recall": rec, "precision": prec})
    pr_chart = alt.Chart(pr_df).mark_line().encode(
        x=alt.X("recall:Q", title="Recall"),
        y=alt.Y("precision:Q", title="Precision"),
    ).properties(title=f"{model_name} - Precision-Recall ({lab})")

    return roc_chart, pr_chart


# ----------------------------
# Rank curves (1 y-axis)
# ----------------------------
def find_rank_where_prob_crosses(scores_sorted_desc, threshold=0.5):
    s = np.asarray(scores_sorted_desc, dtype=float)
    idx = np.where(s <= threshold)[0]
    if idx.size == 0:
        return None
    return int(idx[0] + 1)


def plot_rank_curves(
    y_true,
    y_scores,
    step,
    model_name,
    cls_precision=None,
    cls_recall=None,
):
    y_true = np.asarray(y_true).astype(int)
    y_scores = np.asarray(y_scores).astype(float)

    if y_true.size == 0:
        return None, None
    if np.any(np.isnan(y_scores)) or np.any(np.isinf(y_scores)):
        return None, None

    total_pos = int(y_true.sum())
    if total_pos == 0:
        return None, None

    lab = step_label(step)

    order = np.argsort(-y_scores)
    y_sorted = y_true[order]
    s_sorted = y_scores[order]

    ks = np.arange(1, len(y_sorted) + 1)
    tp_cum = np.cumsum(y_sorted == 1)

    precision_k = tp_cum / ks
    recall_k = tp_cum / total_pos

    k_prob05 = find_rank_where_prob_crosses(s_sorted, threshold=0.5)

    rank_df = pd.DataFrame({
        "k": ks,
        "precision@k": precision_k,
        "recall@k": recall_k,
        "p(odustajanje) po ranku": s_sorted,
    })
    rank_long = rank_df.melt(id_vars=["k"], var_name="metric", value_name="value")

    base = alt.Chart(rank_long).mark_line().encode(
        x=alt.X("k:Q", title="k (broj najrizičnijih studenata)"),
        y=alt.Y("value:Q", title="vrijednost (0..1)", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("metric:N", title=None),
    )

    layers = [base]

    if k_prob05 is not None:
        vline_df = pd.DataFrame({"k": [k_prob05]})
        vline = alt.Chart(vline_df).mark_rule(color="red", strokeDash=[2, 2]).encode(x="k:Q")
        layers.append(vline)

    title_suffix = ""
    if cls_precision is not None and cls_recall is not None:
        title_suffix = f" | precision@0.5={cls_precision:.3f} recall@0.5={cls_recall:.3f}"

    rank_chart = alt.layer(*layers).properties(
        title=f"{model_name} - rank krivulje ({lab}){title_suffix}"
    )

    return rank_chart, k_prob05


# ----------------------------
# Timeline helpers
# ----------------------------
def _local_semester(dt: datetime, start: datetime, approx_days_per_sem=182.5) -> int:
    return int((dt - start).total_seconds() / (approx_days_per_sem * 86_400))


def _phase_from_ac(ac: str) -> str:
    if ac is None:
        return "OST"
    s = str(ac).strip().upper()
    if s.startswith("MI"):
        return "MI"
    if s.startswith("ZI"):
        return "ZI"
    if ("ISPIT" in s) or ("ROK" in s) or (s == "DEKANSKI"):
        return "ROK"
    return "OST"


def _step_from_sem_and_phase(sem_global: int, phase: str) -> int:
    if sem_global <= 3:
        idx = {"MI": 0, "ZI": 1, "ROK": 2}.get(phase, 0)
        return sem_global * 3 + idx
    return 12 + (sem_global - 4)


def _dropout_step_from_dropout_sem(dropout_sem: int | None) -> int | None:
    if dropout_sem is None:
        return None
    if dropout_sem <= 3:
        return dropout_sem * 3 + 2
    return 12 + (dropout_sem - 4)


def _parse_date_yyyy_mm_dd(s: str):
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    try:
        y, m, d = s.split("-")
        return date(int(y), int(m), int(d))
    except Exception:
        return None


def _date_to_dt_zagreb(d: date):
    return datetime(d.year, d.month, d.day, tzinfo=ZoneInfo("Europe/Zagreb"))


def _is_nan(v) -> bool:
    return isinstance(v, float) and np.isnan(v)


def _boolish(x) -> bool:
    if x is None:
        return False
    if isinstance(x, bool):
        return bool(x)
    s = str(x).strip().lower()
    return s in {"1", "true", "t", "yes", "y", "da", "passed", "p"}


def _get_max_points(subj: str, kind: str, fallback: float) -> float:
    mp = MAX_POINTS.get(subj, {}).get(kind)
    if mp is None or mp <= 0:
        return max(1e-9, float(fallback if fallback > 0 else 1.0))
    return float(mp)


def _pct(val: float, denom: float) -> float:
    if denom <= 0:
        return 0.0
    x = float(val) / float(denom)
    if x < 0:
        return 0.0
    if x > 1:
        return 1.0
    return x


# ----------------------------
# Load data + build step buckets
# ----------------------------
def load_stud_data_unified(
    demo_bytes: bytes,
    rokovi_bytes: bytes,
    bodovi_bytes: bytes,
    log,
    ost_visible_at: str,
):
    # --- demography ---
    df_demografija = (
        pl.read_excel(BytesIO(demo_bytes))
        .filter((pl.col("odustao") == 1) | (pl.col("završio") == 1))
        .with_columns(
            pl.col("Šifra raz. Studija").alias("razina"),
            pl.col("Upisana akgod").alias("god_upisa"),
            pl.col("Ispisana akgod").alias("god_ispisa"),
            pl.col("Spol").alias("spol"),
            pl.col("Škola").alias("skola"),
            pl.col("Poštanski broj").alias("post_broj"),
        )
        .select(
            "stud_id",
            "god_upisa",
            "god_ispisa",
            "spol",
            "skola",
            "razina",
            "post_broj",
            "odustao",
        )
    )
    log(f"df_demo rows: {df_demografija.height}")

    df_demografija_cleared = (
        df_demografija
        .filter(pl.col("razina").is_not_null() & (pl.col("razina") > 1))
        .group_by("stud_id", "razina")
        .agg(
            pl.col("odustao").count().alias("n"),
            pl.col("god_upisa").min().alias("gu1"),
            pl.col("god_ispisa").max().alias("gi2"),
            pl.col("spol").first().alias("spol"),
            pl.col("skola").first().alias("skola"),
            pl.col("post_broj").first().alias("post_broj"),
            pl.col("odustao").max().alias("odustao"),
        )
        .filter(pl.col("n") == 1)
        .sort(["stud_id", "gu1"])
    )
    log(f"df_demo_cleared rows: {df_demografija_cleared.height}")
    log(
        "Unique students: "
        f"{df_demografija_cleared.select(pl.col('stud_id').n_unique()).item()}"
    )

    # --- demo dict (durations) ---
    dict_demo = defaultdict(list)
    for stud_id, razina, _, god_upisa, god_ispisa, spol, skola, post_broj, odustao in df_demografija_cleared.iter_rows():
        entry = {
            "razina": int(razina),
            "trajanje": (
                datetime(int(god_upisa), 10, 1, tzinfo=ZoneInfo("Europe/Zagreb")),
                datetime(int(god_ispisa) + 1, 9, 30, 23, 59, 59, tzinfo=ZoneInfo("Europe/Zagreb")),
            ),
            "god_upisa": int(god_upisa),
            "god_ispisa": int(god_ispisa),
            "spol": spol,
            "skola": skola,
            "post_broj": post_broj,
            "odustao": int(odustao),
        }
        dict_demo[stud_id].append(entry)

    # --- stud_static + dropout ---
    stud_static = {}
    for stud_id, entries in dict_demo.items():
        entries_sorted = sorted(entries, key=lambda e: (e["god_upisa"], e["razina"]))
        dropout_sem_global = None

        for e in entries_sorted:
            if e["odustao"] != 1:
                continue
            start, end = e["trajanje"]
            sem_local = _local_semester(end, start)
            n_local = 12 if e["razina"] == 3 else 8
            sem_local = max(0, min(sem_local, n_local - 1))
            sem_global = sem_local if e["razina"] == 3 else (12 + sem_local)
            if dropout_sem_global is None or sem_global < dropout_sem_global:
                dropout_sem_global = sem_global

        dropout_step = _dropout_step_from_dropout_sem(dropout_sem_global)

        base = entries_sorted[0]
        stud_static[stud_id] = {
            "spol": base.get("spol", None),
            "skola": base.get("skola", None),
            "post_broj": base.get("post_broj", None),
            "god_upisa": int(base.get("god_upisa")),
            "dropout_sem": dropout_sem_global,
            "dropout_step": dropout_step,
        }

    log(f"stud_static size: {len(stud_static)}")

    # --- rokovi.csv (activity_code + passed) ---
    df_rokovi = pl.read_csv(BytesIO(rokovi_bytes)).with_columns(
        pl.col("grade_time").str.strptime(
            pl.Datetime("us", "UTC"),
            format="%Y-%m-%d %H:%M:%S%.6f %z",
            strict=False,
        )
    )
    df_rokovi_grp = df_rokovi.group_by("stud_id").agg(
        pl.col("nazivpredmet"),
        pl.col("grade_time"),
        pl.col("score"),
        pl.col("passed"),
        pl.col("activity_code"),
    )
    log(f"rokovi unique students: {df_rokovi.select(pl.col('stud_id').n_unique()).item()}")

    # --- bodovi 1-2 years (robust NUL-safe) ---
    bodovi_stud_ids = []
    bodovi_items_json = []
    for raw_line in bodovi_bytes.splitlines():
        if not raw_line:
            continue
        raw_line = raw_line.replace(b"\x00", b"")
        line = raw_line.decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        parts = line.split(",", 1)
        if len(parts) < 2:
            continue
        sid_part, json_part = parts
        try:
            sid = int(sid_part)
        except Exception:
            continue
        json_part = json_part.strip()
        if json_part.startswith('"') and json_part.endswith('"'):
            json_part = json_part[1:-1]
        json_part = json_part.replace('""', '"')
        bodovi_stud_ids.append(sid)
        bodovi_items_json.append(json_part)

    bodovi_id_set = set(bodovi_stud_ids)
    df_bodovi = pl.DataFrame({"stud_id": bodovi_stud_ids, "items_json": bodovi_items_json})
    log(f"df_bodovi rows: {df_bodovi.height} unique students: {len(bodovi_id_set)}")

    # all_steps
    all_steps = [defaultdict(ddl) for _ in range(28)]

    # observed max
    obs_max_mi = defaultdict(float)
    obs_max_zi = defaultdict(float)
    obs_max_ost_sum = defaultdict(float)

    tmp_ost_sum = defaultdict(float)  # (stud_id, subj, sem_global) -> ost_sum

    # (A) bodovi -> sem0..3: MI/ZI/OST
    for stud_id, items_json in df_bodovi.iter_rows():
        entries = dict_demo.get(stud_id)
        if entries is None or items_json is None:
            continue

        try:
            items = json.loads(items_json)
        except Exception:
            continue
        if not isinstance(items, list) or not items:
            continue

        for it in items:
            if not isinstance(it, dict):
                continue

            subj = it.get("p")
            score = it.get("s")
            ac = it.get("ac")
            st = it.get("st")
            if subj is None:
                continue

            d = _parse_date_yyyy_mm_dd(st)
            if d is None:
                continue
            dt = _date_to_dt_zagreb(d)

            phase = _phase_from_ac(ac)
            sc = 0.0 if score is None else float(score)

            for e in entries:
                start, end = e["trajanje"]
                if not (start <= dt <= end):
                    continue

                n_local = 12 if e["razina"] == 3 else 8
                sem_local = _local_semester(dt, start)
                if not (0 <= sem_local < n_local):
                    continue

                sem_global = sem_local if e["razina"] == 3 else (12 + sem_local)
                if not (0 <= sem_global <= 3):
                    continue

                subj_s = str(subj)

                if phase == "MI":
                    step = _step_from_sem_and_phase(sem_global, "MI")
                    all_steps[step][stud_id][subj_s].append(("MI", sc))
                    obs_max_mi[subj_s] = max(obs_max_mi[subj_s], sc)

                elif phase == "ZI":
                    step = _step_from_sem_and_phase(sem_global, "ZI")
                    all_steps[step][stud_id][subj_s].append(("ZI", sc))
                    obs_max_zi[subj_s] = max(obs_max_zi[subj_s], sc)

                elif phase == "OST":
                    # OST visible at ZI (or MI if chosen)
                    ost_step_phase = ost_visible_at
                    step = _step_from_sem_and_phase(sem_global, ost_step_phase)
                    all_steps[step][stud_id][subj_s].append(("OST", sc))

                    key = (stud_id, subj_s, sem_global)
                    tmp_ost_sum[key] += sc
                    obs_max_ost_sum[subj_s] = max(obs_max_ost_sum[subj_s], tmp_ost_sum[key])

                else:
                    pass

    # (B) rokovi.csv -> timeline:
    for stud_id, nps, gts, ss, ps, acs in df_rokovi_grp.iter_rows():
        entries = dict_demo.get(stud_id)
        if entries is None:
            continue

        for subj_name, gt, score, passed_flag, act_code in zip(nps, gts, ss, ps, acs):
            if gt is None:
                continue

            subj_s = str(subj_name)
            sc = 0.0 if score is None else float(score)
            is_pass = _boolish(passed_flag)
            ac_u = "" if act_code is None else str(act_code).strip().upper()
            is_kont = (ac_u == "KONT")

            for e in entries:
                b, end = e["trajanje"]
                if not (b <= gt <= end):
                    continue

                n_local = 12 if e["razina"] == 3 else 8
                sem_local = _local_semester(gt, b)
                if not (0 <= sem_local < n_local):
                    continue

                sem_global = sem_local if e["razina"] == 3 else (12 + sem_local)

                if 0 <= sem_global <= 3:
                    step = _step_from_sem_and_phase(sem_global, "ROK")
                    if not is_kont:
                        all_steps[step][stud_id][subj_s].append(("ROK_ATT", 1.0))
                    if is_pass:
                        all_steps[step][stud_id][subj_s].append(("PASSED", 1.0))

                elif 4 <= sem_global < 20:
                    step = _step_from_sem_and_phase(sem_global, "ROK")
                    all_steps[step][stud_id][subj_s].append(("LATE_SCORE", sc))
                    if not is_kont:
                        all_steps[step][stud_id][subj_s].append(("ROK_ATT", 1.0))
                    if is_pass:
                        all_steps[step][stud_id][subj_s].append(("PASSED", 1.0))

    for t in range(28):
        log(f"DEBUG filled {step_label(t)}: students_with_any_activity={len(all_steps[t])}")

    observed = {
        "MI": dict(obs_max_mi),
        "ZI": dict(obs_max_zi),
        "OST_SUM": dict(obs_max_ost_sum),
    }

    return stud_static, all_steps, observed, bodovi_id_set


def freeze_all_steps(all_steps):
    frozen = []
    for step_map in all_steps:
        step_dict = {}
        for sid, subj_map in step_map.items():
            subj_dict = {}
            for subj, events in subj_map.items():
                subj_dict[subj] = list(events)
            step_dict[sid] = subj_dict
        frozen.append(step_dict)
    return frozen


def thaw_all_steps(frozen_steps):
    thawed = []
    for step_dict in frozen_steps:
        step_map = defaultdict(ddl)
        for sid, subj_dict in step_dict.items():
            for subj, events in subj_dict.items():
                step_map[sid][subj].extend(events)
        thawed.append(step_map)
    return thawed


def _df_to_payload(df: pd.DataFrame | None):
    if df is None:
        return None
    return {
        "columns": list(df.columns),
        "records": df.to_dict(orient="records"),
    }


def _df_from_payload(payload):
    if payload is None:
        return None
    return pd.DataFrame(payload.get("records", []), columns=payload.get("columns"))


def _chart_to_payload(chart):
    if chart is None:
        return None
    return chart.to_dict()


def _chart_from_payload(payload):
    if payload is None:
        return None
    return alt.Chart.from_dict(payload)


def serialize_results(results_list, include_charts: bool = True):
    out = []
    for r in results_list or []:
        out.append({
            "step": r["step"],
            "step_label": r["step_label"],
            "model": r["model"],
            "k_prob05": r["k_prob05"],
            "cls_precision_thr05": r["cls_precision_thr05"],
            "cls_recall_thr05": r["cls_recall_thr05"],
            "n_test": r["n_test"],
            "n_pos_test": r["n_pos_test"],
            "n_pred_pos_thr05": r["n_pred_pos_thr05"],
            "n_cohort": r["n_cohort"],
            "n_pos_cohort": r["n_pos_cohort"],
            "n_risky": r.get("n_risky", 0),
            "classification_report": _df_to_payload(r.get("classification_report")),
            "confusion_matrix": _df_to_payload(r.get("confusion_matrix")),
            "risk_list": _df_to_payload(r.get("risk_list")),
            "roc_fig": _chart_to_payload(r.get("roc_fig")) if include_charts else None,
            "pr_fig": _chart_to_payload(r.get("pr_fig")) if include_charts else None,
            "rank_fig": _chart_to_payload(r.get("rank_fig")) if include_charts else None,
        })
    return out


def deserialize_results(payload_list):
    results = []
    for r in payload_list or []:
        results.append({
            "step": r["step"],
            "step_label": r["step_label"],
            "model": r["model"],
            "k_prob05": r["k_prob05"],
            "cls_precision_thr05": r["cls_precision_thr05"],
            "cls_recall_thr05": r["cls_recall_thr05"],
            "n_test": r["n_test"],
            "n_pos_test": r["n_pos_test"],
            "n_pred_pos_thr05": r["n_pred_pos_thr05"],
            "n_cohort": r["n_cohort"],
            "n_pos_cohort": r["n_pos_cohort"],
            "n_risky": r.get("n_risky", 0),
            "classification_report": _df_from_payload(r.get("classification_report")),
            "confusion_matrix": _df_from_payload(r.get("confusion_matrix")),
            "risk_list": _df_from_payload(r.get("risk_list")),
            "roc_fig": None,
            "pr_fig": None,
            "rank_fig": None,
        })
    return results


def save_history(current_results, current_logs, prev_results, prev_logs):
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "current": {
            "results": serialize_results(current_results, include_charts=False),
            "logs": current_logs,
        },
        "previous": {
            "results": serialize_results(prev_results, include_charts=False),
            "logs": prev_logs,
        },
    }
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f)


def load_history():
    if not HISTORY_PATH.exists():
        return None
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return None
    current = payload.get("current") or {}
    prev = payload.get("previous") or {}
    return {
        "current": {
            "results": deserialize_results(current.get("results")),
            "logs": current.get("logs") or [],
        },
        "previous": {
            "results": deserialize_results(prev.get("results")),
            "logs": prev.get("logs") or [],
        },
    }


@st.cache_data(show_spinner=False)
def cached_load_stud_data_unified(
    demo_bytes: bytes,
    rokovi_bytes: bytes,
    bodovi_bytes: bytes,
    ost_visible_at: str,
):
    logs = []

    def _log(msg: str):
        s = str(msg)
        s_up = s.upper()
        if s_up.startswith("DEBUG"):
            level = "DEBUG"
        elif s_up.startswith("ERROR"):
            level = "ERROR"
        elif s_up.startswith("WARN") or s_up.startswith("WARNING"):
            level = "WARN"
        else:
            level = "INFO"
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logs.append((ts, level, s))

    stud_static, all_steps, observed, bodovi_id_set = load_stud_data_unified(
        demo_bytes=demo_bytes,
        rokovi_bytes=rokovi_bytes,
        bodovi_bytes=bodovi_bytes,
        log=_log,
        ost_visible_at=ost_visible_at,
    )
    frozen_steps = freeze_all_steps(all_steps)
    return stud_static, frozen_steps, observed, bodovi_id_set, logs


# ----------------------------
# Split helper (time-based)
# ----------------------------
def split_train_test(stud_ids, y, X, stud_static, test_size=0.3, split_mode="time", log=None):
    if split_mode == "random":
        try:
            return train_test_split(X, y, stud_ids, test_size=test_size, random_state=42, stratify=y)
        except Exception:
            return train_test_split(X, y, stud_ids, test_size=test_size, random_state=42)

    # time split: by god_upisa
    years = np.array([stud_static[int(sid)]["god_upisa"] for sid in stud_ids], dtype=int)
    uniq_sorted = np.sort(np.unique(years))

    total = len(stud_ids)
    target_test = int(round(total * test_size))
    test_years = []
    acc = 0
    for yr in uniq_sorted[::-1]:
        c = int((years == yr).sum())
        test_years.append(yr)
        acc += c
        if acc >= target_test:
            break
    test_years = set(test_years)

    test_mask = np.array([yr in test_years for yr in years], dtype=bool)

    X_train = X.loc[~test_mask].copy()
    X_test = X.loc[test_mask].copy()
    y_train = y[~test_mask]
    y_test = y[test_mask]
    id_train = stud_ids[~test_mask]
    id_test = stud_ids[test_mask]

    if log is not None:
        log(f"DEBUG split(time): test_years={sorted(test_years)}")
        log(
            "DEBUG split(time): "
            f"train={len(y_train)} test={len(y_test)} "
            f"test_share={len(y_test)/max(1,len(y)):.3f}"
        )

    return X_train, X_test, y_train, y_test, id_train, id_test


# ----------------------------
# Train + eval per step
# ----------------------------
def train_test_model_unified(
    stud_static,
    all_steps,
    observed,
    bodovi_id_set,
    log,
    test_size=0.3,
    split_mode="time",
    horizon_steps=None,
    min_students_after_filter=50,
    min_pos_for_training=10,
    on_status=None,
    on_result=None,
):
    results = []

    stud_ids_all = sorted(stud_static.keys())
    bodovi_mask_all = np.array([sid in bodovi_id_set for sid in stud_ids_all], dtype=bool)

    # subjects early (0..11)
    early_subjects = set()
    for step in range(12):
        for stud_map in all_steps[step].values():
            early_subjects.update(stud_map.keys())
    early_subjects = sorted(early_subjects)

    # subjects late (12..27)
    late_subjects = set()
    for step in range(12, 28):
        for stud_map in all_steps[step].values():
            late_subjects.update(stud_map.keys())
    late_subjects = sorted(late_subjects)

    state_early = {}
    state_late = {}

    for step in range(18):
        if on_status is not None:
            on_status(f"Step {step} ({step_label(step)}): building features")
        log("\n" + "=" * 20 + f" {step_label(step)} (step={step}) " + "=" * 20)

        feats = {
            "stud_id": stud_ids_all,
            "dropout_step": [stud_static[s].get("dropout_step", None) for s in stud_ids_all],
            "spol": [stud_static[s].get("spol") for s in stud_ids_all],
            "skola": [stud_static[s].get("skola") for s in stud_ids_all],
            "post_broj": [stud_static[s].get("post_broj") for s in stud_ids_all],
        }

        if step <= 11:
            for subj in early_subjects:
                feats[f"{subj}__MI_pct"] = []
                feats[f"{subj}__ZI_pct"] = []
                feats[f"{subj}__OST_pct"] = []
                feats[f"{subj}__ROK_cnt"] = []
                feats[f"{subj}__passed"] = []

            for sid in stud_ids_all:
                subj_events = all_steps[step].get(sid, {})

                for subj in early_subjects:
                    key = (sid, subj)
                    st = state_early.get(key)
                    if st is None:
                        st = {"MI_raw": 0.0, "ZI_raw": 0.0, "OST_sum_raw": 0.0, "ROK_cnt": 0, "passed": 0}

                    evs = subj_events.get(subj, [])
                    if evs:
                        for kind, val in evs:
                            if kind == "MI":
                                st["MI_raw"] = float(val)
                            elif kind == "ZI":
                                st["ZI_raw"] = float(val)
                            elif kind == "OST":
                                st["OST_sum_raw"] = float(st["OST_sum_raw"]) + float(val)
                            elif kind == "ROK_ATT":
                                st["ROK_cnt"] = int(st["ROK_cnt"]) + 1
                            elif kind == "PASSED":
                                st["passed"] = 1

                    mi_den = _get_max_points(subj, "MI", observed["MI"].get(subj, 1.0))
                    zi_den = _get_max_points(subj, "ZI", observed["ZI"].get(subj, 1.0))
                    ost_den = _get_max_points(subj, "OST", observed["OST_SUM"].get(subj, 1.0))

                    feats[f"{subj}__MI_pct"].append(float(_pct(st["MI_raw"], mi_den)))
                    feats[f"{subj}__ZI_pct"].append(float(_pct(st["ZI_raw"], zi_den)))
                    feats[f"{subj}__OST_pct"].append(float(_pct(st["OST_sum_raw"], ost_den)))
                    feats[f"{subj}__ROK_cnt"].append(int(st["ROK_cnt"]))
                    feats[f"{subj}__passed"].append(int(st["passed"]))

                    state_early[key] = st

        else:
            for subj in late_subjects:
                feats[f"{subj}_max"] = []
                feats[f"{subj}_cnt"] = []
                feats[f"{subj}__ROK_cnt"] = []
                feats[f"{subj}__passed"] = []

            for sid in stud_ids_all:
                subj_events = all_steps[step].get(sid, {})

                for subj in late_subjects:
                    key = (sid, subj)
                    st = state_late.get(key)
                    if st is None:
                        st = {"score_max": 0.0, "score_cnt": 0, "ROK_cnt": 0, "passed": 0}

                    evs = subj_events.get(subj, [])
                    if evs:
                        for kind, val in evs:
                            if kind == "LATE_SCORE":
                                sc = float(val)
                                st["score_max"] = max(float(st["score_max"]), sc)
                                st["score_cnt"] = int(st["score_cnt"]) + 1
                            elif kind == "ROK_ATT":
                                st["ROK_cnt"] = int(st["ROK_cnt"]) + 1
                            elif kind == "PASSED":
                                st["passed"] = 1

                    feats[f"{subj}_max"].append(float(st["score_max"]))
                    feats[f"{subj}_cnt"].append(int(st["score_cnt"]))
                    feats[f"{subj}__ROK_cnt"].append(int(st["ROK_cnt"]))
                    feats[f"{subj}__passed"].append(int(st["passed"]))
                    state_late[key] = st

        # reached
        num_cols = [k for k in feats.keys() if k not in ("stud_id", "dropout_step", "spol", "skola", "post_broj")]
        reached = np.zeros(len(stud_ids_all), dtype=bool)
        for k in num_cols:
            v = np.asarray(feats[k])
            if v.dtype.kind in ("i", "u"):
                reached |= (v > 0)
            else:
                reached |= (np.asarray(v, dtype=float) != 0.0)

        # not left before this step
        ds = np.array([(-1 if (v is None or _is_nan(v)) else int(v)) for v in feats["dropout_step"]], dtype=int)
        not_left_mask = (ds == -1) | (ds >= step)

        eligible_mask = reached & not_left_mask

        # step0..11 only students from bodovi file
        if step <= 11:
            eligible_mask = eligible_mask & bodovi_mask_all

        log(f"DEBUG {step_label(step)}: reached={int(reached.sum())}/{len(stud_ids_all)}")
        log(
            f"DEBUG {step_label(step)}: eligible_cohort={int(eligible_mask.sum())} "
            f"(bodovi_max={int(bodovi_mask_all.sum()) if step<=11 else 'NA'})"
        )

        if int(eligible_mask.sum()) < min_students_after_filter:
            log(f"{step_label(step)}: premalo studenata -> preskačem")
            continue

        idx = np.where(eligible_mask)[0]
        feats_eligible = {k: [v[i] for i in idx] for k, v in feats.items()}
        df = pl.DataFrame(feats_eligible)

        stud_ids = df["stud_id"].to_numpy()
        dropout_step_arr = df["dropout_step"].to_numpy()

        # label
        if horizon_steps is None:
            y = np.array([(1 if (v == v and int(v) >= step) else 0) for v in dropout_step_arr], dtype=int)
            log(f"DEBUG {step_label(step)}: positives={int(y.sum())} (label: dropout_step>=step)")
        else:
            hi = step + int(horizon_steps) - 1
            y = np.array([(1 if (v == v and step <= int(v) <= hi) else 0) for v in dropout_step_arr], dtype=int)
            log(f"DEBUG {step_label(step)}: positives={int(y.sum())} (label: within [{step},{hi}])")

        if len(np.unique(y)) < 2:
            log(f"{step_label(step)}: samo jedna klasa u y -> preskačem")
            continue
        if int(y.sum()) < min_pos_for_training:
            log(f"{step_label(step)}: premalo pozitivnih -> preskačem")
            continue

        X = df.drop(["stud_id", "dropout_step"]).to_pandas()

        # split
        X_train, X_test, y_train, y_test, id_train, id_test = split_train_test(
            stud_ids=stud_ids,
            y=y,
            X=X,
            stud_static=stud_static,
            test_size=test_size,
            split_mode=split_mode,
            log=log,
        )

        # preprocessing
        num_sel = make_column_selector(dtype_include=np.number)
        cat_sel = make_column_selector(dtype_exclude=np.number)

        preprocessor = make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_sel),
            (make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), cat_sel),
            verbose_feature_names_out=False,
        )

        def evaluate_model(model_name, model):
            if on_status is not None:
                on_status(f"Step {step} ({step_label(step)}): training {model_name}")
            model.fit(X_train, y_train)
            y_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_proba >= 0.5).astype(int)

            cls_prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
            cls_rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)

            roc_fig, pr_fig = plot_curves(y_test, y_proba, step, model_name=model_name)
            rank_fig, k_prob05 = plot_rank_curves(
                y_test, y_proba, step,
                model_name=model_name,
                cls_precision=cls_prec,
                cls_recall=cls_rec,
            )

            report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            conf = confusion_matrix(y_test, y_pred)

            risk_df = pd.DataFrame({
                "stud_id": id_test,
                "dropout_proba": y_proba,
            })
            risk_df = risk_df[risk_df["dropout_proba"] >= 0.5].sort_values(
                "dropout_proba", ascending=False
            )
            n_risky = int(risk_df.shape[0])

            result = {
                "step": int(step),
                "step_label": step_label(step),
                "model": model_name,
                "k_prob05": (-1 if k_prob05 is None else int(k_prob05)),
                "cls_precision_thr05": float(cls_prec),
                "cls_recall_thr05": float(cls_rec),
                "n_test": int(len(y_test)),
                "n_pos_test": int(np.sum(y_test)),
                "n_pred_pos_thr05": int(np.sum(y_proba >= 0.5)),
                "n_cohort": int(len(y)),
                "n_pos_cohort": int(np.sum(y)),
                "classification_report": pd.DataFrame(report_dict).transpose(),
                "confusion_matrix": pd.DataFrame(conf, index=["true_0", "true_1"], columns=["pred_0", "pred_1"]),
                "risk_list": risk_df,
                "n_risky": n_risky,
                "roc_fig": roc_fig,
                "pr_fig": pr_fig,
                "rank_fig": rank_fig,
            }
            results.append(result)
            if on_result is not None:
                on_result(result)

        # RandomForest
        model_rf = make_pipeline(
            preprocessor,
            RandomForestClassifier(
                class_weight="balanced",
                random_state=42,
                n_estimators=300,
                n_jobs=-1,
            ),
        )
        evaluate_model("RandomForest", model_rf)

        # HistGradientBoost
        base_hgb = HistGradientBoostingClassifier(class_weight="balanced", random_state=42)
        model_hgb = make_pipeline(
            preprocessor,
            CalibratedClassifierCV(base_hgb, method="isotonic", cv=3),
        )
        evaluate_model("HistGradBoost", model_hgb)

        # SVM
        model_svm = make_pipeline(
            preprocessor,
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42),
        )
        evaluate_model("SVM", model_svm)

    return results


def main():
    st.set_page_config(page_title="Predict App", layout="wide")
    st.title("Student Dropout Prediction")

    st.markdown("Upload the required files, adjust parameters, and run the pipeline.")

    if "history_loaded" not in st.session_state:
        hist = load_history()
        if hist:
            st.session_state["results"] = hist.get("current", {}).get("results")
            st.session_state["logs"] = hist.get("current", {}).get("logs")
            prev_hist = hist.get("previous", {})
            if prev_hist.get("results") or prev_hist.get("logs"):
                st.session_state["history_prev"] = {
                    "results": prev_hist.get("results"),
                    "logs": prev_hist.get("logs"),
                }
        st.session_state["history_loaded"] = True

    def render_logs(entries):
        if not entries:
            return
        rows = []
        color_map = {
            "DEBUG": "#9ca3af",
            "INFO": "#e5e7eb",
            "WARN": "#fbbf24",
            "ERROR": "#f87171",
        }
        for ts, level, msg in entries:
            color = color_map.get(level, "#111827")
            line = f"{ts} [{level}] {msg}"
            rows.append(
                "<div style='font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, \"Liberation Mono\", \"Courier New\", monospace; "
                f"white-space: pre; color: {color};'>{html.escape(line)}</div>"
            )
        st.markdown("".join(rows), unsafe_allow_html=True)

    with st.sidebar:
        st.header("Inputs")
        demo_file = st.file_uploader("Demographic data", type=["xlsx"], accept_multiple_files=False)
        rokovi_file = st.file_uploader("Exams data", type=["csv"], accept_multiple_files=False)
        bodovi_file = st.file_uploader("First two years data", type=["csv"], accept_multiple_files=False)

        st.header("Parameters")
        test_size = st.slider("Test size", min_value=0.1, max_value=0.5, value=TEST_SIZE_DEFAULT, step=0.05)
        use_api = st.checkbox("Use API backend", value=False)
        api_url = st.text_input("API base URL", value="http://127.0.0.1:8000")

        if "running" not in st.session_state:
            st.session_state["running"] = False
        run_btn = st.button("Run", type="primary", width="stretch", disabled=st.session_state["running"])
        clear_history = st.button("Clear history", width="stretch")

        if clear_history:
            if HISTORY_PATH.exists():
                try:
                    HISTORY_PATH.unlink()
                except Exception:
                    pass
            st.session_state.pop("history_prev", None)
            st.session_state.pop("results", None)
            st.session_state.pop("logs", None)
            st.session_state["history_loaded"] = False

    if run_btn:
        st.session_state["running"] = True
        if not demo_file or not rokovi_file or not bodovi_file:
            st.error("Please upload all three required files.")
            st.session_state["running"] = False
            return

        try:
            if "results" in st.session_state:
                st.session_state["history_prev"] = {
                    "results": st.session_state.get("results"),
                    "logs": st.session_state.get("logs"),
                }

            horizon_val = HORIZON_STEPS_DEFAULT

            log_lines = []
            def log(msg: str):
                s = str(msg)
                s_up = s.upper()
                if s_up.startswith("DEBUG"):
                    level = "DEBUG"
                elif s_up.startswith("ERROR"):
                    level = "ERROR"
                elif s_up.startswith("WARN") or s_up.startswith("WARNING"):
                    level = "WARN"
                else:
                    level = "INFO"
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                log_lines.append((ts, level, s))

            status_ph = st.empty()
            progress_ph = st.progress(0)
            summary_ph = st.empty()
            results_ph = st.empty()
            log_ph = st.empty()

            def render_summary(results_list):
                if not results_list:
                    return
                summary_df = pd.DataFrame([
                    {
                        "step": r["step"],
                        "step_label": r["step_label"],
                        "model": r["model"],
                        "k_prob05": r["k_prob05"],
                        "cls_precision_thr05": r["cls_precision_thr05"],
                        "cls_recall_thr05": r["cls_recall_thr05"],
                        "n_test": r["n_test"],
                        "n_pos_test": r["n_pos_test"],
                        "n_pred_pos_thr05": r["n_pred_pos_thr05"],
                        "n_cohort": r["n_cohort"],
                        "n_pos_cohort": r["n_pos_cohort"],
                    }
                    for r in results_list
                ])
                summary_ph.subheader("Partial Summary")
                summary_ph.dataframe(summary_df, width="stretch")

            def render_results_tabs(results_list):
                if not results_list:
                    return
                steps_local = sorted({r["step"] for r in results_list})
                with results_ph.container():
                    st.subheader("Results So Far")
                    tabs = st.tabs([f"{s} - {step_label(s)}" for s in steps_local])
                    for tab, step_val in zip(tabs, steps_local):
                        with tab:
                            step_results = [r for r in results_list if r["step"] == step_val]
                            if not step_results:
                                st.warning("No results for this step yet.")
                                continue
                            for r in step_results:
                                with st.expander(f"{r['model']} details", expanded=False):
                                    st.subheader(f"Details: {r['step_label']} - {r['model']}")
                                    col1, col2 = st.columns(2)
                                    with col1:
                                        st.markdown("**Classification Report**")
                                        st.dataframe(r["classification_report"], width="stretch")
                                    with col2:
                                        st.markdown("**Confusion Matrix**")
                                        st.dataframe(r["confusion_matrix"], width="stretch")
                                    st.markdown(f"**Test set students (p >= 0.5)** — count: {r.get('n_risky', 0)}")
                                    if r["risk_list"] is not None and not r["risk_list"].empty:
                                        st.dataframe(r["risk_list"], width="stretch")
                                    else:
                                        st.caption("No test-set students with probability >= 0.5 for this model/step.")
                                    st.subheader("Curves")
                                    if r["roc_fig"] is not None:
                                        st.altair_chart(r["roc_fig"], width="stretch")
                                    if r["pr_fig"] is not None:
                                        st.altair_chart(r["pr_fig"], width="stretch")
                                    if r["rank_fig"] is not None:
                                        st.altair_chart(r["rank_fig"], width="stretch")

            def on_status(msg: str):
                status_ph.info(msg)

            results_live = []
            total_est = 18 * 3

            def on_result(res):
                results_live.append(res)
                render_summary(results_live)
                render_results_tabs(results_live)
                with log_ph.container():
                    st.markdown("---")
                    st.markdown("**Logs**")
                    render_logs(log_lines[-500:])
                progress_ph.progress(min(1.0, len(results_live) / max(1, total_est)))

            if use_api:
                with st.spinner("Submitting job to API..."):
                    on_status("Submitting job to API...")
                    files = {
                        "demo_file": ("demographic.xlsx", demo_file.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
                        "rokovi_file": ("exams.csv", rokovi_file.getvalue(), "text/csv"),
                        "bodovi_file": ("first_two_years.csv", bodovi_file.getvalue(), "text/csv"),
                    }
                    data = {"test_size": str(test_size)}
                    resp = requests.post(f"{api_url.rstrip('/')}/jobs", files=files, data=data, timeout=60)
                    resp.raise_for_status()
                    job_id = resp.json().get("job_id")
                    if not job_id:
                        raise RuntimeError("API did not return job_id")

                on_status(f"Job submitted: {job_id}")
                status = "queued"
                while status in {"queued", "running"}:
                    time.sleep(2)
                    poll = requests.get(f"{api_url.rstrip('/')}/jobs/{job_id}", timeout=60)
                    poll.raise_for_status()
                    payload = poll.json()
                    status = payload.get("status", "unknown")
                    status_msg = payload.get("status_msg", "")
                    on_status(f"{status}: {status_msg}")

                    log_lines = payload.get("logs", []) or []
                    results_live = deserialize_results(payload.get("results") or [])
                    render_summary(results_live)
                    render_results_tabs(results_live)
                    with log_ph.container():
                        st.markdown("---")
                        st.markdown("**Logs**")
                        render_logs(log_lines[-500:])
                    progress_ph.progress(min(1.0, len(results_live) / max(1, total_est)))

                if status != "done":
                    raise RuntimeError(f"API job ended with status: {status}")

                results = results_live
            else:
                with st.spinner("Running pipeline..."):
                    on_status("Loading data...")
                    stud_static, all_steps, observed, bodovi_id_set, cached_logs = cached_load_stud_data_unified(
                        demo_bytes=demo_file.getvalue(),
                        rokovi_bytes=rokovi_file.getvalue(),
                        bodovi_bytes=bodovi_file.getvalue(),
                        ost_visible_at=OST_VISIBLE_AT_DEFAULT,
                    )
                    all_steps = thaw_all_steps(all_steps)
                    log_lines.extend(cached_logs)

                    results = train_test_model_unified(
                        stud_static,
                        all_steps,
                        observed=observed,
                        bodovi_id_set=bodovi_id_set,
                        log=log,
                        test_size=test_size,
                        split_mode=SPLIT_MODE_DEFAULT,
                        horizon_steps=horizon_val,
                        min_students_after_filter=50,
                        min_pos_for_training=10,
                        on_status=on_status,
                        on_result=on_result,
                    )

            st.session_state["results"] = results
            st.session_state["logs"] = log_lines
            progress_ph.empty()
            status_ph.success("Finished")
            save_history(
                current_results=st.session_state.get("results"),
                current_logs=st.session_state.get("logs"),
                prev_results=st.session_state.get("history_prev", {}).get("results"),
                prev_logs=st.session_state.get("history_prev", {}).get("logs"),
            )

        except Exception as e:
            st.error(f"Error: {repr(e)}")
            st.text(traceback.format_exc())
        finally:
            st.session_state["running"] = False

    if "results" in st.session_state:
        results = st.session_state["results"]
        if not results:
            st.warning("No results to show (all steps skipped).")
            return

        summary_df = pd.DataFrame([
            {
                "step": r["step"],
                "step_label": r["step_label"],
                "model": r["model"],
                "k_prob05": r["k_prob05"],
                "cls_precision_thr05": r["cls_precision_thr05"],
                "cls_recall_thr05": r["cls_recall_thr05"],
                "n_test": r["n_test"],
                "n_pos_test": r["n_pos_test"],
                "n_pred_pos_thr05": r["n_pred_pos_thr05"],
                "n_cohort": r["n_cohort"],
                "n_pos_cohort": r["n_pos_cohort"],
            }
            for r in results
        ])

        with st.expander("Summary", expanded=False):
            st.dataframe(summary_df, width="stretch")

        steps = sorted(summary_df["step"].unique().tolist())
        step_tabs = st.tabs([f"{s} - {step_label(s)}" for s in steps])

        for tab, step_val in zip(step_tabs, steps):
            with tab:
                step_results = [r for r in results if r["step"] == step_val]
                if not step_results:
                    st.warning("No results for this step.")
                    continue

                for r in step_results:
                    with st.expander(f"{r['model']} details", expanded=False):
                        st.subheader(f"Details: {r['step_label']} - {r['model']}")

                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown("**Classification Report**")
                            st.dataframe(r["classification_report"], width="stretch")
                        with col2:
                            st.markdown("**Confusion Matrix**")
                            st.dataframe(r["confusion_matrix"], width="stretch")
                        st.markdown(f"**Test set students (p >= 0.5)** — count: {r.get('n_risky', 0)}")
                        if r["risk_list"] is not None and not r["risk_list"].empty:
                            st.dataframe(r["risk_list"], width="stretch")
                        else:
                            st.caption("No test-set students with probability >= 0.5 for this model/step.")

                        st.subheader("Curves")
                        if r["roc_fig"] is not None:
                            st.altair_chart(r["roc_fig"], width="stretch")
                        if r["pr_fig"] is not None:
                            st.altair_chart(r["pr_fig"], width="stretch")
                        if r["rank_fig"] is not None:
                            st.altair_chart(r["rank_fig"], width="stretch")

        with st.expander("Logs"):
            st.markdown("---")
            st.markdown("**Logs**")
            render_logs(st.session_state.get("logs", []))

    if "history_prev" in st.session_state and st.session_state["history_prev"]:
        st.markdown("---")
        st.subheader("History")
        prev = st.session_state["history_prev"]
        with st.expander("Previous Run (History)"):
            prev_results = prev.get("results") or []
            if prev_results:
                prev_summary_df = pd.DataFrame([
                    {
                        "step": r["step"],
                        "step_label": r["step_label"],
                        "model": r["model"],
                        "k_prob05": r["k_prob05"],
                        "cls_precision_thr05": r["cls_precision_thr05"],
                        "cls_recall_thr05": r["cls_recall_thr05"],
                        "n_test": r["n_test"],
                        "n_pos_test": r["n_pos_test"],
                        "n_pred_pos_thr05": r["n_pred_pos_thr05"],
                        "n_cohort": r["n_cohort"],
                        "n_pos_cohort": r["n_pos_cohort"],
                    }
                    for r in prev_results
                ])

                st.subheader("Summary (Previous Run)")
                st.dataframe(prev_summary_df, width="stretch")

                prev_steps = sorted(prev_summary_df["step"].unique().tolist())
                prev_tabs = st.tabs([f"{s} - {step_label(s)}" for s in prev_steps])

                for tab, step_val in zip(prev_tabs, prev_steps):
                    with tab:
                        step_results = [r for r in prev_results if r["step"] == step_val]
                        if not step_results:
                            st.warning("No results for this step.")
                            continue

                        for r in step_results:
                            with st.expander(f"{r['model']} details", expanded=False):
                                st.subheader(f"Details: {r['step_label']} - {r['model']}")

                                col1, col2 = st.columns(2)
                                with col1:
                                    st.markdown("**Classification Report**")
                                    st.dataframe(r["classification_report"], width="stretch")
                                with col2:
                                    st.markdown("**Confusion Matrix**")
                                    st.dataframe(r["confusion_matrix"], width="stretch")

                                st.markdown(f"**Test set students (p >= 0.5)** — count: {r.get('n_risky', 0)}")
                                if r["risk_list"] is not None and not r["risk_list"].empty:
                                    st.dataframe(r["risk_list"], width="stretch")
                                else:
                                    st.caption("No test-set students with probability >= 0.5 for this model/step.")

                                st.subheader("Curves")
                                if r["roc_fig"] is not None:
                                    st.altair_chart(r["roc_fig"], width="stretch")
                                if r["pr_fig"] is not None:
                                    st.altair_chart(r["pr_fig"], width="stretch")
                                if r["rank_fig"] is not None:
                                    st.altair_chart(r["rank_fig"], width="stretch")
            else:
                st.caption("No previous run stored.")

            prev_logs = prev.get("logs") or []
            if prev_logs:
                st.markdown("---")
                st.markdown("**Logs (Previous Run)**")
                render_logs(prev_logs)


if __name__ == "__main__":
    main()
