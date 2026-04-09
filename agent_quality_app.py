import base64
import io
import json
import os
import re
import shutil
import time
import uuid
import threading
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np
from flask import Flask, jsonify, request, send_file
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 复用你已有的识别/归因/修复/评估实现
# 注意：你的脚本在桌面目录 `必做题/` 下，并不是标准 Python 包（未必有 __init__.py）。
# 因此这里通过 sys.path 把该目录加入搜索路径，再按文件名导入。
import sys

APP_ROOT = Path(__file__).resolve().parent
# 部署时优先使用项目内的 run_quality_repair.py；本地开发仍可使用桌面「必做题」目录
_algo_dir = APP_ROOT if (APP_ROOT / "run_quality_repair.py").exists() else (APP_ROOT.parent / "必做题")
sys.path.insert(0, str(_algo_dir))

from run_quality_repair import (  # type: ignore
    BASELINE_RATIO,
    DRIFT_ROLL,
    DRIFT_Z,
    HAMPel_K,
    MIN_VALID_POINTS,
    SMOOTH_K,
    detect_anomalies,
    hampel_filter,
    moving_mean,
    plot_before_after,
    pick_network_storage_columns,
    pick_value_column,
    repair_series,
    robust_z_score,
    safe_to_datetime_series,
)
RUNS_ROOT = APP_ROOT / "runs"
RUNS_ROOT.mkdir(parents=True, exist_ok=True)

app = Flask(__name__, static_folder="static", static_url_path="/static")
DEFAULT_BATCH_ROOT = r"C:\Users\14167\Desktop\chentao"
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def _safe_int(x, default=0):
    try:
        return int(x)
    except Exception:
        return default


def _type_label(t: int) -> str:
    return {1: "尖峰", 2: "漂移", 3: "缺失"}.get(int(t), "未知")


def _layer_label(l: int) -> str:
    return {0: "传感器层", 1: "网络层", 2: "存储层"}.get(int(l), "未知层")


def _plot_with_location_labels(
    t: pd.Series,
    v_before: np.ndarray,
    v_after: np.ndarray,
    types: np.ndarray,
    layers: np.ndarray,
    out_path: Path,
    title: str,
):
    plt.figure(figsize=(12, 4.6))
    plt.plot(t, v_before, label="Before", alpha=0.55, linewidth=1.3, color="#4C78A8")
    plt.plot(t, v_after, label="After", alpha=0.9, linewidth=1.5, color="#16A085")
    idx = np.where(types != 0)[0]
    if len(idx) > 0:
        cmap = {1: "#D62728", 2: "#FF7F0E", 3: "#2CA02C"}
        for typ in [1, 2, 3]:
            m = idx[types[idx] == typ]
            if len(m) == 0:
                continue
            # 图例用英文，避免 Linux 服务器缺中文字体导致渲染异常
            plot_lbl = {1: "Spike", 2: "Drift", 3: "Missing"}.get(typ, "?")
            plt.scatter(
                np.array(t)[m],
                v_after[m],
                s=12,
                c=cmap[typ],
                label=plot_lbl,
                zorder=4,
                alpha=0.9,
            )
    # 注：图上不再叠加文字标签，避免遮挡；详细定位信息放在页面“定位明细”和 anomaly_points.csv 中。
    # 不显示标题，确保画面只保留曲线与异常点
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=210)
    plt.close()


def process_one_excel(file_bytes: bytes, filename: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 保存临时文件
    # 注意：pandas.read_excel 对 file-like 有时会受限，这里保持稳健做法：落盘再读
    # 文件夹上传时 filename 可能包含相对路径（如 a/b/c.xlsx），
    # 这里统一取 basename，避免因中间目录不存在导致写盘失败。
    safe_name = Path(str(filename)).name or "uploaded_file.xlsx"
    tmp_path = out_dir / safe_name
    tmp_path.write_bytes(file_bytes)

    # 1) 读取并定位时间列、主值列、网络/存储辅助列
    suffix = tmp_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(tmp_path, encoding="utf-8", errors="replace")
    elif suffix == ".xls":
        # 兼容老 Excel
        df = pd.read_excel(tmp_path, engine="xlrd")
    else:
        df = pd.read_excel(tmp_path, engine="openpyxl")
    time_cands = safe_to_datetime_series(df)
    if not time_cands:
        raise RuntimeError("未能从表格中识别出可解析的时间列（time column）。")
    time_col, _t_series = time_cands[0]

    # 允许小样本：如果上传数据点太少，可下调阈值
    value_col = None
    try:
        value_col = pick_value_column(df, time_col=time_col)
    except Exception:
        value_col = None

    if value_col is None:
        # 兜底：选数值列中方差最大的那列（排除 time_col）
        numeric_scores = {}
        for c in df.columns:
            if c == time_col:
                continue
            x = pd.to_numeric(df[c], errors="coerce")
            valid = x.dropna()
            if len(valid) < 30:
                continue
            if float(valid.std()) < 1e-8:
                continue
            numeric_scores[c] = float(valid.std())
        if not numeric_scores:
            raise RuntimeError("未能识别出主监测数值列（value column）。")
        value_col = max(numeric_scores, key=numeric_scores.get)

    cols_map = pick_network_storage_columns(df)
    network_cols = cols_map["network"]
    storage_cols = cols_map["storage"]

    # 2) 整理序列并构建数组
    df2 = df.copy()
    df2["__t"] = pd.to_datetime(df2[time_col], errors="coerce")
    df2["__v"] = pd.to_numeric(df2[value_col], errors="coerce")
    df2 = df2.sort_values("__t")
    t = df2["__t"].reset_index(drop=True)
    v = df2["__v"].to_numpy(dtype=float)

    net_metrics = []
    for c in network_cols:
        x = pd.to_numeric(df2[c], errors="coerce").to_numpy(dtype=float)
        net_metrics.append(x)

    sto_metrics = []
    for c in storage_cols:
        x = pd.to_numeric(df2[c], errors="coerce").to_numpy(dtype=float)
        sto_metrics.append(x)

    # 3) 识别：异常类型 + 归因层级
    types, layers = detect_anomalies(v, net_metrics, sto_metrics)

    # 4) 修复
    # 重要：如果识别阶段判定“无异常点”，则不对数据做任何改动（避免兜底平滑造成误解）
    # 只有检测到异常时，才执行插值/Hampel/漂移校正/平滑等修复动作
    if (types != 0).any():
        v_repair = repair_series(t, v, types)
        repair_applied = True
    else:
        v_repair = v.astype(np.float32, copy=True)
        repair_applied = False

    # 5) 评估指标（与原脚本一致：基线中位数的平均绝对偏差；以及异常点的稳健z下降）
    baseline_end = max(30, int(len(v) * BASELINE_RATIO))
    base = v[:baseline_end]
    base_med = float(pd.Series(base).median())
    before_dev = float(pd.Series(abs(v - base_med)).mean())
    after_dev = float(pd.Series(abs(v_repair - base_med)).mean())

    before_anom = (
        float(pd.Series(abs(robust_z_score(v))).where(types != 0).mean())
        if (types != 0).any()
        else 0.0
    )
    after_anom = (
        float(pd.Series(abs(robust_z_score(v_repair))).where(types != 0).mean())
        if (types != 0).any()
        else 0.0
    )

    # 6) 输出文件：before_after 图 + repair_detail.csv + summary.json
    out_plot = out_dir / "before_after.png"
    _plot_with_location_labels(
        t,
        v,
        v_repair,
        types,
        layers,
        out_plot,
        title=f"{filename}: repair (points={int((types!=0).sum())})",
    )

    out_csv = out_dir / "repair_detail.csv"
    pd.DataFrame(
        {
            "time": t.astype(str),
            "value_before": v,
            "value_after": v_repair,
            "anomaly_type": types,
            "anomaly_layer": layers,
        }
    ).to_csv(out_csv, index=False, encoding="utf-8-sig")
    # 额外输出：定位明细（便于展示“归因点/时间/空间/对象”）
    idx = np.where(types != 0)[0]
    points = []
    for k in idx:
        points.append(
            {
                "index": int(k),
                "定位时间": str(t.iloc[k]),
                "归因点": _type_label(int(types[k])),
                "定位空间": _layer_label(int(layers[k])),
                "定位对象": value_col,
                "value_before": float(v[k]) if pd.notna(v[k]) else None,
                "value_after": float(v_repair[k]) if pd.notna(v_repair[k]) else None,
            }
        )
    pd.DataFrame(points).to_csv(out_dir / "anomaly_points.csv", index=False, encoding="utf-8-sig")

    summary = {
        "sample": filename,
        "time_col": time_col,
        "value_col": value_col,
        "network_cols": network_cols,
        "storage_cols": storage_cols,
        "num_anomaly_points": int((types != 0).sum()),
        "baseline_median": base_med,
        "dev_before": before_dev,
        "dev_after": after_dev,
        "anom_z_before": before_anom,
        "anom_z_after": after_anom,
    }
    summary["repair_applied"] = repair_applied

    # 归纳统计（用于前端快速解释识别结果）
    types_ser = pd.Series(types)
    layers_ser = pd.Series(layers)
    abnormal_mask = types_ser != 0
    type_counts = (
        types_ser[abnormal_mask].value_counts().sort_index().to_dict()
        if abnormal_mask.any()
        else {}
    )
    layer_counts = (
        layers_ser[abnormal_mask].value_counts().sort_index().to_dict()
        if abnormal_mask.any()
        else {}
    )

    summary["anomaly_type_counts"] = type_counts
    summary["anomaly_layer_counts"] = layer_counts
    summary["location_object"] = value_col
    summary["location_points_preview"] = points[:20]
    summary["location_points_total"] = len(points)

    # 云上二次 GET /runs/... 可能失败；内联 base64 写入 summary 供前端与弹窗使用
    plot_data_url = None
    try:
        raw_png = out_plot.read_bytes()
        if raw_png:
            plot_data_url = "data:image/png;base64," + base64.standard_b64encode(
                raw_png
            ).decode("ascii")
    except Exception:
        pass
    summary["plot_data_url"] = plot_data_url

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    return {
        "summary": summary,
        "artifacts": {
            "plot": "before_after.png",
            "detail_csv": "repair_detail.csv",
            "summary_json": "summary.json",
            "location_csv": "anomaly_points.csv",
        },
        "run_id": out_dir.name,
        "plot_data_url": plot_data_url,
    }


def _make_safe_dirname(raw_name: str) -> str:
    name = re.sub(r"[^\w\-.]+", "_", raw_name.strip())
    return name[:80] if name else "sample"


def _collect_input_files(root: Path, only_relevant: bool = True) -> list[Path]:
    all_files: list[Path] = []
    for ext in ("*.xlsx", "*.xls", "*.csv"):
        all_files.extend(root.rglob(ext))

    filtered = []
    for p in all_files:
        p_low = str(p).lower()
        # 排除结果目录和临时目录，避免重复处理自身输出
        if "\\runs\\" in p_low or "\\outputs_quality\\" in p_low:
            continue
        # 排除临时锁文件
        if p.name.startswith("~$"):
            continue
        # 文件太小通常不是有效监测时序
        try:
            if p.stat().st_size < 4096:
                continue
        except Exception:
            pass
        filtered.append(p)

    if not only_relevant:
        return sorted(filtered)

    # 尽量优先与项目主题相关的数据文件
    keys = ["样本", "流量", "压力", "供水", "第一题", "第二题", "water", "flow", "pressure"]
    scored = []
    for p in filtered:
        name = str(p).lower()
        score = 0
        for k in keys:
            if k.lower() in name:
                score += 1
        scored.append((score, p))
    scored.sort(key=lambda x: (-x[0], str(x[1])))
    # 只保留有关键词的文件；若一个都没有则退回全量
    relevant = [p for s, p in scored if s > 0]
    return relevant if relevant else [p for _, p in scored]


def _build_batch_aggregate(rows: list[dict], out_dir: Path) -> dict:
    df = pd.DataFrame(rows)
    if len(df) == 0:
        return {
            "total_files": 0,
            "success_files": 0,
            "failed_files": 0,
            "mean_dev_before": 0.0,
            "mean_dev_after": 0.0,
            "mean_anom_z_before": 0.0,
            "mean_anom_z_after": 0.0,
            "total_anomaly_points": 0,
        }

    # 无论成功与否，都落盘明细，便于排错
    df.to_csv(out_dir / "batch_summary_table.csv", index=False, encoding="utf-8-sig")
    (out_dir / "batch_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ok = df[df["status"] == "ok"].copy()
    if len(ok) == 0:
        return {
            "total_files": int(len(df)),
            "success_files": 0,
            "failed_files": int((df["status"] != "ok").sum()),
            "mean_dev_before": 0.0,
            "mean_dev_after": 0.0,
            "mean_anom_z_before": 0.0,
            "mean_anom_z_after": 0.0,
            "total_anomaly_points": 0,
        }

    # 生成全局可视化
    ok = ok.sort_values("file_name").reset_index(drop=True)
    idx = range(len(ok))
    plt.figure(figsize=(12, 4.5))
    plt.bar([i - 0.2 for i in idx], ok["dev_before"], width=0.4, label="dev_before")
    plt.bar([i + 0.2 for i in idx], ok["dev_after"], width=0.4, label="dev_after")
    plt.xticks(list(idx), ok["file_name"], rotation=70, fontsize=7)
    plt.ylabel("Mean abs deviation to baseline")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "batch_effect_dev_before_after.png", dpi=220)
    plt.close()

    plt.figure(figsize=(12, 4.5))
    plt.bar(ok["file_name"], ok["num_anomaly_points"], color="#4C78A8")
    plt.xticks(rotation=70, fontsize=7)
    plt.ylabel("Anomaly points")
    plt.tight_layout()
    plt.savefig(out_dir / "batch_anomaly_points_bar.png", dpi=220)
    plt.close()

    return {
        "total_files": int(len(df)),
        "success_files": int((df["status"] == "ok").sum()),
        "failed_files": int((df["status"] != "ok").sum()),
        "mean_dev_before": float(ok["dev_before"].mean()),
        "mean_dev_after": float(ok["dev_after"].mean()),
        "mean_anom_z_before": float(ok["anom_z_before"].mean()),
        "mean_anom_z_after": float(ok["anom_z_after"].mean()),
        "total_anomaly_points": int(ok["num_anomaly_points"].sum()),
    }


def _write_batch_docs(
    out_dir: Path,
    root: Path,
    aggregate: dict,
    top_rows: list[dict],
    rows: list[dict],
) -> dict:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    success_rows = [r for r in rows if r.get("status") == "ok"]
    fail_rows = [r for r in rows if r.get("status") != "ok"]

    report_md = f"""# 多模块协同架构（批处理自动报告）

生成时间：{now}  
数据目录：`{root}`

## 1. 项目目标与闭环
本系统围绕“监测 -> 诊断 -> 修复 -> 识别 -> 预警 -> 运维”构建多模块协同链路。  
其中本次实现的核心是“质量治理模块”：识别、归因、修复、评估。

## 2. 模块设计（输入/输出/方法）
- 输入：Excel/CSV 监测序列（time/value）+ 网络/存储辅助指标
- 输出：`repair_detail.csv`、`summary.json`、before/after 图、批处理全局统计图
- 核心方法：
  - 识别：Robust Z-score（尖峰）、滚动基线偏离（漂移）、NaN检测（缺失）
  - 归因：传感器/网络/存储规则化归因（anomaly_layer）
  - 修复：插值 + Hampel + 基线校正 + 轻度平滑
  - 评估：Dev 与 AnomZ 修复前后对比

## 3. 关键公式依据
1) **Robust Z-score**
   - `z(t) = (x(t)-Med(x)) / (1.4826*MAD+eps)`
   - 依据：稳健统计中位数/MAD对离群点不敏感，适于监测脏数据

2) **漂移检测（滚动基线偏离）**
   - 局部滚动均值与基线均值偏差超阈值判为漂移
   - 依据：慢变异常通常表现为长期偏置而非瞬时跳变

3) **缺失修复（时间插值）**
   - 在时间索引下对缺失区段进行线性插值与前后填充
   - 依据：短时缺失可通过局部连续性恢复

4) **尖峰修复（Hampel）**
   - 局部窗口中位数替代高离群点
   - 依据：Hampel对孤立异常点抑制有效且保留主趋势

## 4. 批处理结果总览
- 总文件数：{aggregate.get("total_files", 0)}
- 成功文件：{aggregate.get("success_files", 0)}
- 失败文件：{aggregate.get("failed_files", 0)}
- 异常点总数：{aggregate.get("total_anomaly_points", 0)}
- 平均 Dev：{aggregate.get("mean_dev_before", 0):.4f} -> {aggregate.get("mean_dev_after", 0):.4f}
- 平均 AnomZ：{aggregate.get("mean_anom_z_before", 0):.4f} -> {aggregate.get("mean_anom_z_after", 0):.4f}

## 5. Top10 高异常样本（按异常点数）
{json.dumps(top_rows, ensure_ascii=False, indent=2)}

## 6. 失败样本预览（若有）
{json.dumps(fail_rows[:20], ensure_ascii=False, indent=2)}

## 7. 协同关系（与其他模块）
- 质量治理模块输出可直接作为业务识别模块输入
- 业务识别结果可进入预警模块与运维协同模块，形成闭环
"""

    ppt_md = f"""# PPT逐页文案（自动生成）

## 第1页 背景与目标
城市生命线地下水管网智能监测需形成识别、归因、修复、评估闭环。

## 第2页 多模块架构
数据接入 -> 质量诊断 -> 根因分析 -> 修复决策 -> 业务识别 -> 预警研判 -> 运维协同。

## 第3页 质量治理模块输入输出
输入为监测表格；输出为异常标签、归因层级、修复序列与评估指标。

## 第4页 识别方法
尖峰（Robust Z）、漂移（滚动偏离）、缺失（NaN）、时间一致性处理。

## 第5页 归因方法
传感器/网络/存储三层规则归因与证据解释。

## 第6页 修复方法
缺失插值、尖峰Hampel、漂移基线校正、兜底平滑。

## 第7页 批处理结果总览
总文件 {aggregate.get("total_files", 0)}，成功 {aggregate.get("success_files", 0)}，失败 {aggregate.get("failed_files", 0)}。

## 第8页 全局指标
平均 Dev: {aggregate.get("mean_dev_before", 0):.4f} -> {aggregate.get("mean_dev_after", 0):.4f}
平均 AnomZ: {aggregate.get("mean_anom_z_before", 0):.4f} -> {aggregate.get("mean_anom_z_after", 0):.4f}

## 第9页 Top样本分析
展示异常点最多样本的 before/after 曲线与异常数量。

## 第10页 结论与下一步
本系统已具备完整展示能力并可扩展到业务识别、预警和运维协同。
"""

    method_md = """# 方法与公式依据说明

## A. 识别
- 尖峰：Robust Z-score（Median + MAD）
- 漂移：滚动均值偏离基线
- 缺失：NaN/断档检测

## B. 归因
- anomaly_layer = 0/1/2 对应传感器/网络/存储
- 基于辅助指标共现关系进行规则化归因

## C. 修复
- 缺失：时间插值
- 尖峰：Hampel
- 漂移：基线校正
- 后处理：滚动中位数平滑

## D. 评估
- Dev: 与基线的平均绝对偏差
- AnomZ: 异常点稳健Z强度

## E. 参考依据（关键词）
- Robust statistics
- Hampel filter
- Time series imputation
- Drift detection with rolling baseline
"""

    p1 = out_dir / "项目自动报告_完整.md"
    p2 = out_dir / "PPT逐页文案_自动生成.md"
    p3 = out_dir / "方法公式依据_自动生成.md"
    p1.write_text(report_md, encoding="utf-8")
    p2.write_text(ppt_md, encoding="utf-8")
    p3.write_text(method_md, encoding="utf-8")
    return {
        "auto_report_md": p1.name,
        "ppt_script_md": p2.name,
        "method_formula_md": p3.name,
    }


def _execute_batch(payload: dict, job_state: dict | None = None) -> dict:
    root = Path(str(payload.get("root", DEFAULT_BATCH_ROOT)))
    max_files = _safe_int(payload.get("max_files", 0), 0)
    only_relevant = bool(payload.get("only_relevant", True))

    if not root.exists() or not root.is_dir():
        raise RuntimeError(f"批处理目录不存在: {root}")

    files = _collect_input_files(root, only_relevant=only_relevant)
    if max_files > 0:
        files = files[:max_files]
    if not files:
        raise RuntimeError(f"目录下未找到可处理文件: {root}")

    run_id = "batch-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    out_dir = RUNS_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    total = len(files)
    for i, fp in enumerate(files, start=1):
        if job_state is not None:
            job_state["processed"] = i - 1
            job_state["total"] = total
            job_state["message"] = f"处理中 {i}/{total}: {fp.name}"
            job_state.setdefault("logs", []).append(job_state["message"])

        one_dir = out_dir / f"{i:04d}_{_make_safe_dirname(fp.stem)}"
        one_dir.mkdir(parents=True, exist_ok=True)
        try:
            res = process_one_excel(fp.read_bytes(), fp.name, one_dir)
            s = res["summary"]
            rows.append(
                {
                    "status": "ok",
                    "index": i,
                    "file_name": fp.name,
                    "file_path": str(fp),
                    "run_subdir": one_dir.name,
                    "num_anomaly_points": s["num_anomaly_points"],
                    "dev_before": s["dev_before"],
                    "dev_after": s["dev_after"],
                    "anom_z_before": s["anom_z_before"],
                    "anom_z_after": s["anom_z_after"],
                }
            )
        except Exception as e:
            rows.append(
                {
                    "status": "error",
                    "index": i,
                    "file_name": fp.name,
                    "file_path": str(fp),
                    "run_subdir": one_dir.name,
                    "error": str(e),
                }
            )
            if job_state is not None:
                job_state.setdefault("logs", []).append(f"失败: {fp.name} -> {e}")

    aggregate = _build_batch_aggregate(rows, out_dir)
    top_rows = [r for r in rows if r.get("status") == "ok"]
    top_rows = sorted(top_rows, key=lambda x: x.get("num_anomaly_points", 0), reverse=True)[:10]
    error_rows = [r for r in rows if r.get("status") != "ok"][:20]
    doc_artifacts = _write_batch_docs(out_dir, root, aggregate, top_rows, rows)

    result = {
        "run_id": run_id,
        "root": str(root),
        "aggregate": aggregate,
        "top10": top_rows,
        "errors_preview": error_rows,
        "artifacts": {
            "batch_summary_json": "batch_summary.json",
            "batch_summary_table": "batch_summary_table.csv",
            "batch_effect_dev_before_after": "batch_effect_dev_before_after.png",
            "batch_anomaly_points_bar": "batch_anomaly_points_bar.png",
            **doc_artifacts,
        },
    }
    if job_state is not None:
        job_state["processed"] = total
        job_state["total"] = total
        job_state["message"] = "批处理完成"
        job_state.setdefault("logs", []).append("批处理完成")
    return result


def _execute_batch_upload(
    files_payload: list[dict], max_files: int = 0, job_state: dict | None = None
) -> dict:
    valid_files = []
    for item in files_payload:
        name = str(item.get("name", "")).strip()
        content = item.get("content", b"")
        suffix = os.path.splitext(name)[1].lower()
        if not name:
            continue
        if not isinstance(content, (bytes, bytearray)) or len(content) == 0:
            continue
        if suffix in [".xlsx", ".xls", ".csv"]:
            valid_files.append({"name": name, "content": bytes(content)})
            continue
        if suffix == ".zip":
            try:
                with zipfile.ZipFile(io.BytesIO(bytes(content)), "r") as zf:
                    for member in zf.infolist():
                        if member.is_dir():
                            continue
                        inner_name = member.filename
                        inner_suffix = os.path.splitext(inner_name)[1].lower()
                        if inner_suffix not in [".xlsx", ".xls", ".csv"]:
                            continue
                        with zf.open(member, "r") as fp:
                            valid_files.append(
                                {"name": inner_name, "content": fp.read()}
                            )
            except Exception:
                # zip 解压失败则忽略该文件
                continue

    if max_files > 0:
        valid_files = valid_files[:max_files]
    if not valid_files:
        raise RuntimeError("未检测到可处理文件（支持 .xlsx/.xls/.csv，或包含这些文件的 .zip）。")

    run_id = "batch-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    out_dir = RUNS_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    total = len(valid_files)
    for i, item in enumerate(valid_files, start=1):
        name = item["name"]
        if job_state is not None:
            job_state["processed"] = i - 1
            job_state["total"] = total
            job_state["message"] = f"处理中 {i}/{total}: {name}"
            job_state.setdefault("logs", []).append(job_state["message"])

        one_dir = out_dir / f"{i:04d}_{_make_safe_dirname(Path(name).stem)}"
        one_dir.mkdir(parents=True, exist_ok=True)
        try:
            res = process_one_excel(item["content"], name, one_dir)
            s = res["summary"]
            rows.append(
                {
                    "status": "ok",
                    "index": i,
                    "file_name": name,
                    "file_path": name,
                    "run_subdir": one_dir.name,
                    "num_anomaly_points": s["num_anomaly_points"],
                    "dev_before": s["dev_before"],
                    "dev_after": s["dev_after"],
                    "anom_z_before": s["anom_z_before"],
                    "anom_z_after": s["anom_z_after"],
                }
            )
        except Exception as e:
            rows.append(
                {
                    "status": "error",
                    "index": i,
                    "file_name": name,
                    "file_path": name,
                    "run_subdir": one_dir.name,
                    "error": str(e),
                }
            )
            if job_state is not None:
                job_state.setdefault("logs", []).append(f"失败: {name} -> {e}")

    aggregate = _build_batch_aggregate(rows, out_dir)
    top_rows = [r for r in rows if r.get("status") == "ok"]
    top_rows = sorted(top_rows, key=lambda x: x.get("num_anomaly_points", 0), reverse=True)[:10]
    error_rows = [r for r in rows if r.get("status") != "ok"][:20]
    doc_artifacts = _write_batch_docs(out_dir, Path("uploaded_files"), aggregate, top_rows, rows)

    result = {
        "run_id": run_id,
        "root": "uploaded_files",
        "aggregate": aggregate,
        "top10": top_rows,
        "errors_preview": error_rows,
        "artifacts": {
            "batch_summary_json": "batch_summary.json",
            "batch_summary_table": "batch_summary_table.csv",
            "batch_effect_dev_before_after": "batch_effect_dev_before_after.png",
            "batch_anomaly_points_bar": "batch_anomaly_points_bar.png",
            **doc_artifacts,
        },
    }
    if job_state is not None:
        job_state["processed"] = total
        job_state["total"] = total
        job_state["message"] = "批处理完成"
        job_state.setdefault("logs", []).append("批处理完成")
    return result


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/health")
def health():
    return jsonify({"ok": True})


@app.post("/run")
def run_quality_agent():
    if "file" not in request.files:
        return jsonify({"error": "未上传文件字段：file"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "文件名为空"}), 400

    suffix = os.path.splitext(f.filename)[1].lower()
    if suffix not in [".xlsx", ".xls", ".csv"]:
        return jsonify({"error": "仅支持 .xlsx/.xls/.csv（当前算法以 Excel 为主）"}), 400

    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    out_dir = RUNS_ROOT / run_id

    try:
        content = f.read()
        result = process_one_excel(content, f.filename, out_dir)
        return jsonify(result)
    except Exception as e:
        # 返回错误信息，便于你调试阈值/列名
        return jsonify({"error": str(e), "run_id": run_id}), 500


@app.post("/run_batch")
def run_quality_batch():
    payload = request.get_json(silent=True) or {}
    try:
        result = _execute_batch(payload, job_state=None)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _run_batch_job(job_id: str, payload: dict):
    with JOBS_LOCK:
        job = JOBS[job_id]
    try:
        result = _execute_batch(payload, job_state=job)
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["result"] = result
            JOBS[job_id]["finished_at"] = time.time()
    except Exception as e:
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(e)
            JOBS[job_id]["finished_at"] = time.time()
            JOBS[job_id].setdefault("logs", []).append(f"任务失败: {e}")


def _run_batch_upload_job(job_id: str, files_payload: list[dict], max_files: int):
    with JOBS_LOCK:
        job = JOBS[job_id]
    try:
        result = _execute_batch_upload(files_payload, max_files=max_files, job_state=job)
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "done"
            JOBS[job_id]["result"] = result
            JOBS[job_id]["finished_at"] = time.time()
    except Exception as e:
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(e)
            JOBS[job_id]["finished_at"] = time.time()
            JOBS[job_id].setdefault("logs", []).append(f"任务失败: {e}")


@app.post("/run_batch_async")
def run_batch_async():
    payload = request.get_json(silent=True) or {}
    job_id = "job-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    job_state = {
        "job_id": job_id,
        "status": "running",
        "created_at": time.time(),
        "processed": 0,
        "total": 0,
        "message": "任务已创建",
        "logs": ["任务已创建，准备启动批处理…"],
    }
    with JOBS_LOCK:
        JOBS[job_id] = job_state
    t = threading.Thread(target=_run_batch_job, args=(job_id, payload), daemon=True)
    t.start()
    return jsonify({"job_id": job_id, "status": "running"})


@app.post("/run_batch_async_upload")
def run_batch_async_upload():
    files = request.files.getlist("files")
    max_files = _safe_int(request.form.get("max_files", "0"), 0)

    files_payload = []
    for f in files:
        if not f or not f.filename:
            continue
        files_payload.append({"name": f.filename, "content": f.read()})

    if not files_payload:
        return jsonify({"error": "请上传至少一个文件（.xlsx/.xls/.csv 或 .zip）"}), 400

    job_id = "job-" + time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    job_state = {
        "job_id": job_id,
        "status": "running",
        "created_at": time.time(),
        "processed": 0,
        "total": 0,
        "message": "任务已创建",
        "logs": ["任务已创建，准备启动批处理…"],
    }
    with JOBS_LOCK:
        JOBS[job_id] = job_state
    t = threading.Thread(
        target=_run_batch_upload_job, args=(job_id, files_payload, max_files), daemon=True
    )
    t.start()
    return jsonify({"job_id": job_id, "status": "running"})


@app.get("/job/<job_id>")
def get_job(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404
    # 返回轻量信息 + 最近日志
    logs = job.get("logs", [])
    data = {
        "job_id": job_id,
        "status": job.get("status"),
        "processed": job.get("processed", 0),
        "total": job.get("total", 0),
        "message": job.get("message", ""),
        "logs_tail": logs[-20:],
    }
    if job.get("status") == "done":
        data["result"] = job.get("result", {})
    if job.get("status") == "error":
        data["error"] = job.get("error", "unknown error")
    return jsonify(data)


@app.get("/runs/<run_id>/<path:fname>")
def get_run_file(run_id, fname):
    runs_root = RUNS_ROOT.resolve()
    try:
        safe_root = (runs_root / run_id).resolve()
        safe_root.relative_to(runs_root)
    except (ValueError, OSError):
        return jsonify({"error": "not found"}), 404
    try:
        p = (safe_root / fname).resolve()
        p.relative_to(safe_root)
    except (ValueError, OSError):
        return jsonify({"error": "not found"}), 404
    if not p.is_file():
        return jsonify({"error": "not found"}), 404
    mt = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".csv": "text/csv; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".md": "text/markdown; charset=utf-8",
    }.get(p.suffix.lower(), "application/octet-stream")
    return send_file(p, mimetype=mt, max_age=0)


if __name__ == "__main__":
    # 本地：http://127.0.0.1:5000/；云平台通过环境变量 PORT 注入端口
    _port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=_port, debug=False)

