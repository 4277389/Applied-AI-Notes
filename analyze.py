#!/usr/bin/env python3
"""Configured preliminary analysis for CRD or RCBD potassium-rate trials.

This script deliberately does not infer the experimental design, trait
directions, units, practical thresholds, or a potassium product conversion.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scipy
    from scipy import stats
    import statsmodels
    import statsmodels.api as sm
    from statsmodels.formula.api import ols
    from statsmodels.stats.multitest import multipletests
except ImportError as exc:
    print(
        "Missing analysis dependency. Install pandas, numpy, scipy, "
        f"statsmodels, and matplotlib in the project environment. Detail: {exc}",
        file=sys.stderr,
    )
    raise SystemExit(2)


ALLOWED_CORRECTIONS = {"holm", "hs", "bonferroni", "sidak", "fdr_bh", "fdr_by"}
ALLOWED_DOSE_MODELS = {"none", "linear", "quadratic"}
ALLOWED_TRAIT_CORRECTIONS = {"none", "holm"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stop(message: str) -> None:
    print(f"Configuration or analysis stopped: {message}", file=sys.stderr)
    raise SystemExit(2)


def is_blank(series: pd.Series) -> pd.Series:
    return series.map(lambda value: isinstance(value, str) and not value.strip())


def format_number(value: float) -> str:
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:.12g}"


def slugify(value: str, fallback: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")
    return slug[:60] if slug else fallback


def markdown_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def finite_numeric(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    values = values.where(np.isfinite(values.astype(float)))
    return values


def load_config(path: Path) -> dict:
    if not path.is_file():
        stop(f"config file does not exist: {path}")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        stop(f"cannot read JSON config: {exc}")

    design = str(config.get("design", "")).lower()
    if design not in {"crd", "rcbd"}:
        stop("design must be declared as crd or rcbd; other designs require a custom model")

    data_cfg = config.get("data", {})
    columns = config.get("columns", {})
    analysis = config.get("analysis", {})
    if not data_cfg.get("path"):
        stop("data.path is required")
    if not columns.get("k_rate"):
        stop("columns.k_rate is required")
    traits = columns.get("traits")
    if not isinstance(traits, list) or not traits:
        stop("columns.traits must contain at least one trait mapping")

    normalized_traits = []
    seen = set()
    for item in traits:
        if isinstance(item, str):
            item = {"column": item}
        if not isinstance(item, dict) or not item.get("column"):
            stop("each traits item must be a column name or an object with column")
        if item["column"] in seen:
            stop(f"duplicate trait mapping: {item['column']}")
        seen.add(item["column"])
        normalized_traits.append(
            {
                "column": str(item["column"]),
                "label": str(item.get("label") or item["column"]),
                "unit": str(item.get("unit") or ""),
            }
        )
    columns["traits"] = normalized_traits

    if design == "rcbd" and not columns.get("block"):
        stop("columns.block is required when design is rcbd")
    if design == "crd" and columns.get("block"):
        stop("columns.block is populated while design is crd; declare the correct design")

    alpha = float(analysis.get("alpha", 0.05))
    if not 0 < alpha < 1:
        stop("analysis.alpha must be between 0 and 1")
    correction = str(analysis.get("pairwise_correction", "holm")).lower()
    if correction not in ALLOWED_CORRECTIONS:
        stop(f"unsupported pairwise correction: {correction}")
    dose_model = str(analysis.get("dose_model", "none")).lower()
    if dose_model not in ALLOWED_DOSE_MODELS:
        stop(f"unsupported dose_model: {dose_model}")
    multiple_traits = str(analysis.get("multiple_traits", "none")).lower()
    if multiple_traits not in ALLOWED_TRAIT_CORRECTIONS:
        stop(f"unsupported multiple_traits correction: {multiple_traits}")
    language = str(analysis.get("language", "zh-CN"))
    if language != "zh-CN":
        stop("the bundled report template supports language zh-CN only")

    config["design"] = design
    config["analysis"] = {
        "alpha": alpha,
        "pairwise_correction": correction,
        "dose_model": dose_model,
        "multiple_traits": multiple_traits,
        "language": language,
    }
    return config


def read_table(data_path: Path, sheet: object) -> pd.DataFrame:
    suffix = data_path.suffix.lower()
    if suffix == ".csv":
        try:
            return pd.read_csv(data_path).reset_index(drop=True)
        except Exception as exc:
            stop(f"cannot read CSV input: {exc}")
    if suffix == ".xlsx":
        try:
            return pd.read_excel(data_path, sheet_name=sheet, engine="openpyxl").reset_index(drop=True)
        except Exception as exc:
            stop(f"cannot read XLSX input or worksheet: {exc}")
    stop("data.path must point to a .csv or .xlsx file")
    raise AssertionError("unreachable")


def describe_groups(work: pd.DataFrame, levels: list[str], alpha: float) -> pd.DataFrame:
    records = []
    for level in levels:
        values = work.loc[work["_k_cat"] == level, "_y"].dropna()
        n = len(values)
        sd = float(values.std(ddof=1)) if n > 1 else float("nan")
        half = (
            float(stats.t.ppf(1 - alpha / 2, n - 1)) * sd / np.sqrt(n)
            if n > 1
            else float("nan")
        )
        mean = float(values.mean()) if n else float("nan")
        records.append(
            {
                "k_rate": float(level),
                "n": n,
                "mean": mean,
                "sd": sd,
                "median": float(values.median()) if n else float("nan"),
                "q1": float(values.quantile(0.25)) if n else float("nan"),
                "q3": float(values.quantile(0.75)) if n else float("nan"),
                "min": float(values.min()) if n else float("nan"),
                "max": float(values.max()) if n else float("nan"),
                "raw_mean_ci_low": mean - half,
                "raw_mean_ci_high": mean + half,
            }
        )
    return pd.DataFrame(records)


def plot_distribution(
    work: pd.DataFrame,
    levels: list[str],
    label: str,
    unit: str,
    destination: Path,
) -> None:
    arrays = [work.loc[work["_k_cat"] == level, "_y"].dropna().to_numpy() for level in levels]
    fig, ax = plt.subplots(figsize=(max(7.0, 1.1 * len(levels) + 4), 5.5))
    ax.boxplot(arrays, showfliers=False, patch_artist=False)
    rng = np.random.default_rng(20261215)
    for index, values in enumerate(arrays, start=1):
        jitter = rng.uniform(-0.08, 0.08, size=len(values))
        ax.scatter(
            np.full(len(values), index) + jitter,
            values,
            s=28,
            alpha=0.7,
            color="#1f4e79",
            zorder=3,
        )
        ax.text(index, 1.02, f"n={len(values)}", ha="center", va="bottom", transform=ax.get_xaxis_transform())
    ax.set_xticks(range(1, len(levels) + 1))
    ax.set_xticklabels(levels)
    ax.set_xlabel("钾肥施用量（按项目配置的原单位）")
    ax.set_ylabel(f"{label}（{unit}）" if unit else label)
    ax.set_title("按钾肥施用量的原始观测分布")
    fig.tight_layout()
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_means(descriptive: pd.DataFrame, label: str, unit: str, destination: Path) -> None:
    x = descriptive["k_rate"].to_numpy(dtype=float)
    means = descriptive["mean"].to_numpy(dtype=float)
    lower = means - descriptive["raw_mean_ci_low"].to_numpy(dtype=float)
    upper = descriptive["raw_mean_ci_high"].to_numpy(dtype=float) - means
    yerr = np.vstack([lower, upper])
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.errorbar(x, means, yerr=yerr, fmt="o-", capsize=5, color="#b22222")
    ax.set_xlabel("钾肥施用量（按项目配置的原单位）")
    ax.set_ylabel(f"{label}（{unit}）" if unit else label)
    ax.set_title("原始组均值及 95% 置信区间")
    ax.grid(axis="y", alpha=0.25)
    fig.text(0.5, 0.01, "误差线为各组原始均值的 95% t 置信区间，不是区组调整后的效应区间。", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_residual_diagnostics(
    fitted: np.ndarray,
    residuals: np.ndarray,
    label: str,
    destination: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].scatter(fitted, residuals, s=30, alpha=0.75, color="#1f4e79")
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_xlabel("模型拟合值")
    axes[0].set_ylabel("残差")
    axes[0].set_title("拟合值—残差")
    axes[0].grid(alpha=0.2)

    if len(residuals) >= 3:
        stats.probplot(residuals, dist="norm", plot=axes[1])
        axes[1].set_title("残差正态 QQ 图")
    else:
        axes[1].text(0.5, 0.5, "样本量不足，未绘制 QQ 图", ha="center", va="center")
        axes[1].set_axis_off()
    fig.suptitle(f"模型诊断：{label}")
    fig.tight_layout()
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def safe_test(function, *args, **kwargs) -> tuple[float, float, str]:
    try:
        result = function(*args, **kwargs)
        return float(result.statistic), float(result.pvalue), "completed"
    except Exception as exc:
        return float("nan"), float("nan"), f"failed: {exc}"


def analyze_trait(
    source: pd.DataFrame,
    config: dict,
    trait: dict,
    index: int,
    output_dir: Path,
    figures_dir: Path,
) -> dict:
    columns = config["columns"]
    alpha = config["analysis"]["alpha"]
    design = config["design"]
    trait_column = trait["column"]
    required = {columns["k_rate"], trait_column}
    if columns.get("block"):
        required.add(columns["block"])
    if columns.get("unit_id"):
        required.add(columns["unit_id"])

    trait_slug = slugify(trait_column, f"trait_{index + 1}")
    result = {
        "column": trait_column,
        "label": trait["label"],
        "unit": trait["unit"],
        "slug": trait_slug,
        "excluded_rows": 0,
        "p_raw": float("nan"),
        "p_reported": float("nan"),
        "status_note": "",
        "error": "",
        "descriptive": None,
        "pairwise": None,
        "trend": None,
        "summary": {},
    }

    raw_k = source[columns["k_rate"]]
    k_values = finite_numeric(raw_k)
    k_missing = raw_k.isna() | is_blank(raw_k)
    k_invalid = ~k_missing & k_values.isna()
    raw_y = source[trait_column]
    y_values = finite_numeric(raw_y)
    y_missing = raw_y.isna() | is_blank(raw_y)
    y_invalid = ~y_missing & y_values.isna()

    block_missing = pd.Series(False, index=source.index)
    block_text = pd.Series("", index=source.index, dtype="string")
    if design == "rcbd":
        raw_block = source[columns["block"]]
        block_missing = raw_block.isna() | is_blank(raw_block)
        block_text = raw_block.astype("string").str.strip()

    valid = ~k_missing & ~k_invalid & ~y_missing & ~y_invalid & ~block_missing
    work = pd.DataFrame(
        {
            "_source_row": np.arange(2, len(source) + 2),
            "_y": y_values,
            "_k": k_values,
            "_block": block_text,
        }
    )
    work = work.loc[valid].copy()
    if work.empty:
        result["error"] = "没有可用于分析的完整观测"
    else:
        numeric_levels = sorted(work["_k"].unique().tolist())
        level_labels = {value: format_number(value) for value in numeric_levels}
        work["_k_cat"] = work["_k"].map(level_labels)
        ordered_levels = [level_labels[value] for value in numeric_levels]
        result["descriptive"] = describe_groups(work, ordered_levels, alpha)
        result["descriptive"].insert(0, "trait_column", trait_column)

        coverage_rows = []
        if design == "rcbd":
            blocks = sorted(work["_block"].dropna().unique().tolist())
            for level in ordered_levels:
                for block in blocks:
                    count = int(
                        ((work["_k_cat"] == level) & (work["_block"] == block)).sum()
                    )
                    coverage_rows.append(
                        {"trait_column": trait_column, "k_rate": level, "block": block, "n": count}
                    )
        else:
            for level in ordered_levels:
                coverage_rows.append(
                    {
                        "trait_column": trait_column,
                        "k_rate": level,
                        "block": "not_applicable_crd",
                        "n": int((work["_k_cat"] == level).sum()),
                    }
                )
        pd.DataFrame(coverage_rows).to_csv(
            output_dir / f"design_coverage_{trait_slug}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        counts = result["descriptive"]["n"]
        if len(numeric_levels) < 2 or counts.min() < 2:
            result["error"] = "至少需要两个剂量水平，且每个水平至少有 2 个完整观测"
        elif design == "rcbd" and work["_block"].nunique(dropna=True) < 2:
            result["error"] = "随机完全区组分析至少需要两个有数据的区组"

    exclusion_mask = ~valid
    result["excluded_rows"] = int(exclusion_mask.sum())
    if exclusion_mask.any():
        exclusion = source.loc[exclusion_mask].copy()
        reasons = []
        for row_index in exclusion.index:
            row_reasons = []
            if k_missing.loc[row_index]:
                row_reasons.append("k_rate_missing")
            elif k_invalid.loc[row_index]:
                row_reasons.append("k_rate_not_finite_numeric")
            if y_missing.loc[row_index]:
                row_reasons.append("trait_missing")
            elif y_invalid.loc[row_index]:
                row_reasons.append("trait_not_finite_numeric")
            if design == "rcbd" and block_missing.loc[row_index]:
                row_reasons.append("block_missing")
            reasons.append(";".join(row_reasons))
        exclusion.insert(0, "_source_row", np.arange(2, len(source) + 2)[exclusion_mask.to_numpy()])
        exclusion["exclusion_reasons"] = reasons
        exclusion.to_csv(output_dir / f"exclusions_{trait_slug}.csv", index=False, encoding="utf-8-sig")

    if result["error"]:
        return result

    descriptive = result["descriptive"]
    plot_distribution(
        work,
        ordered_levels,
        trait["label"],
        trait["unit"],
        figures_dir / f"{trait_slug}_distribution.png",
    )
    plot_means(
        descriptive,
        trait["label"],
        trait["unit"],
        figures_dir / f"{trait_slug}_mean_ci.png",
    )

    model_data = work.copy()
    model_data["_k_cat"] = pd.Categorical(model_data["_k_cat"], categories=ordered_levels, ordered=True)
    formula = "_y ~ C(_k_cat)"
    term_name = "C(_k_cat)"
    if design == "rcbd":
        model_data["_block"] = pd.Categorical(model_data["_block"])
        formula += " + C(_block)"

    try:
        model = ols(formula, data=model_data).fit()
        anova = sm.stats.anova_lm(model, typ=2)
        treatment_row = anova.loc[term_name]
        f_value = float(treatment_row["F"])
        p_raw = float(treatment_row["PR(>F)"])
        df_num = float(treatment_row["df"])
        df_den = float(anova.loc["Residual", "df"])
        partial_eta2 = (
            (f_value * df_num) / (f_value * df_num + df_den)
            if np.isfinite(f_value) and f_value >= 0
            else float("nan")
        )
    except Exception as exc:
        result["error"] = f"主模型拟合失败：{exc}"
        return result

    result["p_raw"] = p_raw
    result["p_reported"] = p_raw
    result["summary"].update(
        {
            "formula": formula,
            "n": int(len(model_data)),
            "k_levels": ordered_levels,
            "F": f_value,
            "df_num": df_num,
            "df_den": df_den,
            "p_raw": p_raw,
            "partial_eta2": partial_eta2,
            "anova_table": anova.reset_index(),
        }
    )

    residuals = np.asarray(model.resid, dtype=float)
    fitted = np.asarray(model.fittedvalues, dtype=float)
    shapiro_stat, shapiro_p, shapiro_status = (
        safe_test(stats.shapiro, residuals)
        if 3 <= len(residuals) <= 5000
        else (float("nan"), float("nan"), "skipped: outside documented sample-size support")
    )
    groups = [
        model_data.loc[model_data["_k_cat"] == level, "_y"].to_numpy(dtype=float)
        for level in ordered_levels
    ]
    variance_stat, variance_p, variance_status = safe_test(
        stats.levene, *groups, center="median"
    )
    plot_residual_diagnostics(
        fitted,
        residuals,
        trait["label"],
        figures_dir / f"{trait_slug}_residuals.png",
    )

    result["summary"].update(
        {
            "shapiro_stat": shapiro_stat,
            "shapiro_p": shapiro_p,
            "shapiro_status": shapiro_status,
            "levene_stat": variance_stat,
            "levene_p": variance_p,
            "levene_status": variance_status,
        }
    )

    if np.isfinite(variance_p) and variance_p < alpha:
        try:
            robust_anova = sm.stats.anova_lm(model, typ=2, robust="hc3")
            robust_row = robust_anova.loc[term_name]
            result["summary"]["hc3_F"] = float(robust_row["F"])
            result["summary"]["hc3_p"] = float(robust_row["PR(>F)"])
            result["summary"]["hc3_status"] = "completed"
            robust_anova.reset_index().to_csv(
                output_dir / f"anova_hc3_{trait_slug}.csv", index=False, encoding="utf-8-sig"
            )
        except Exception as exc:
            result["summary"]["hc3_status"] = f"failed: {exc}"
    else:
        result["summary"]["hc3_status"] = "not_run: no variance diagnostic flag"

    try:
        pairwise = model.t_test_pairwise(
            term_name,
            method=config["analysis"]["pairwise_correction"],
            alpha=alpha,
        )
        pairwise_frame = pairwise.result_frame.copy()
        pairwise_frame.insert(0, "trait_column", trait_column)
        pairwise_frame.to_csv(
            output_dir / f"pairwise_{trait_slug}.csv", index=True, encoding="utf-8-sig"
        )
        result["pairwise"] = pairwise_frame
    except Exception as exc:
        result["summary"]["pairwise_status"] = f"failed: {exc}"

    dose_model = config["analysis"]["dose_model"]
    if dose_model != "none":
        dose_data = model_data.copy()
        dose_sd = float(dose_data["_k"].std(ddof=1))
        if len(dose_data["_k"].unique()) >= 3 and dose_sd > 0:
            dose_data["_k_z"] = (dose_data["_k"] - dose_data["_k"].mean()) / dose_sd
            dose_formula = "_y ~ _k_z"
            trend_terms = ["_k_z"]
            if dose_model == "quadratic":
                dose_data["_k_z2"] = dose_data["_k_z"] ** 2
                dose_formula += " + _k_z2"
                trend_terms.append("_k_z2")
            if design == "rcbd":
                dose_formula += " + C(_block)"
            try:
                dose_fit = ols(dose_formula, data=dose_data).fit()
                dose_anova = sm.stats.anova_lm(dose_fit, typ=2).reset_index()
                dose_anova.insert(0, "trait_column", trait_column)
                dose_anova["analysis_nature"] = "exploratory unless pre-specified in project protocol"
                dose_anova.to_csv(
                    output_dir / f"dose_model_{trait_slug}.csv", index=False, encoding="utf-8-sig"
                )
                result["trend"] = dose_anova
                result["summary"]["dose_formula"] = dose_formula
                result["summary"]["dose_terms"] = trend_terms
            except Exception as exc:
                result["summary"]["dose_status"] = f"failed: {exc}"
        else:
            result["summary"]["dose_status"] = (
                "skipped: quadratic requires at least 3 rates; no trend requires varying numeric rates"
            )

    return result


def format_p(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    return "<0.001" if value < 0.001 else f"{value:.4f}"


def write_report(
    destination: Path,
    data_path: Path,
    config: dict,
    results: list[dict],
    output_dir: Path,
) -> None:
    alpha = config["analysis"]["alpha"]
    trait_count = len(results)
    multiple_traits = config["analysis"]["multiple_traits"]
    lines = [
        "# 钾肥施用量与目标性状初步分析报告",
        "",
        f"- 输入文件：`{data_path.name}`（SHA-256：`{sha256_file(data_path)}`）",
        f"- 设计：`{config['design']}`",
        f"- 显著性水平：{alpha}",
        f"- 两两比较校正：`{config['analysis']['pairwise_correction']}`",
        f"- 跨性状校正：`{multiple_traits}`",
        "",
        "> 这是受规则约束的初步报告。最终研究结论必须核对原始观测、区组覆盖、两两比较方向和区间、实际意义阈值及敏感性分析后再定稿。",
        "",
    ]

    if trait_count > 1 and multiple_traits == "none":
        lines.extend(
            [
                "当前未执行跨性状多重校正。若没有预先指定主要终点，下列单个性状的显著结果应作为探索性证据解释。",
                "",
            ]
        )

    summary_rows = []
    for item in results:
        summary = item["summary"]
        if item["error"]:
            summary_rows.append(
                [markdown_cell(item["label"]), "暂不能判断", "NA", "NA", "NA", item["error"]]
            )
        else:
            summary_rows.append(
                [
                    markdown_cell(item["label"]),
                    item["status_note"] or "需按报告规则判定",
                    format_p(summary["F"]) if np.isfinite(summary["F"]) else "NA",
                    f"{summary['df_num']:.0f}, {summary['df_den']:.0f}",
                    format_p(item["p_reported"]),
                    f"{summary['partial_eta2']:.3f}" if np.isfinite(summary["partial_eta2"]) else "NA",
                ]
            )

    lines.extend(
        [
            "## 结果总览",
            "",
            "| 性状 | 当前证据状态 | F | 自由度 | 报告 p | 偏 η² |",
            "|---|---|---:|---|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append("| " + " | ".join(row[:6]) + " |")
    lines.append("")

    for item in results:
        label = markdown_cell(item["label"])
        unit = markdown_cell(item["unit"] or "项目未提供单位")
        lines.extend([f"## {label}", ""])
        lines.append(f"- 原始列：`{item['column']}`；单位：{unit}")
        if item["error"]:
            lines.extend([f"- 未完成推断：{item['error']}", ""])
            continue

        summary = item["summary"]
        n_total = summary["n"]
        lines.extend(
            [
                f"- 模型：`{summary['formula']}`；完整观测数：{n_total}；排除行数：{item['excluded_rows']}",
                f"- 处理效应：F({summary['df_num']:.0f}, {summary['df_den']:.0f})={summary['F']:.4f}，原始 p={format_p(summary['p_raw'])}，偏 η²={summary['partial_eta2']:.3f}",
            ]
        )
        if multiple_traits == "holm":
            lines.append(
                f"- Holm 跨性状校正后 p={format_p(item['p_reported'])}（校正族为能够完成主检验的全部配置性状）"
            )
        else:
            lines.append(f"- 跨性状校正后 p：未执行；报告 p={format_p(item['p_reported'])}")

        assumptions_flagged = []
        if np.isfinite(summary["levene_p"]) and summary["levene_p"] < alpha:
            assumptions_flagged.append("各组离散程度诊断提示差异")
            hc3_text = (
                f"HC3 敏感性 p={format_p(summary['hc3_p'])}"
                if np.isfinite(summary.get("hc3_p", float("nan")))
                else f"HC3 未成功：{summary.get('hc3_status', 'unknown')}"
            )
            lines.append(f"- 离散度诊断：Levene p={format_p(summary['levene_p'])}；{hc3_text}")
        if np.isfinite(summary["shapiro_p"]) and summary["shapiro_p"] < alpha:
            assumptions_flagged.append("残差正态性诊断提示偏离")
            lines.append(f"- 残差诊断：Shapiro-Wilk p={format_p(summary['shapiro_p'])}")
        if not assumptions_flagged:
            lines.append("- 自动诊断未提示超过阈值的问题；这不等于模型假设已被证明。")

        detectable = bool(np.isfinite(item["p_reported"]) and item["p_reported"] < alpha)
        if item["status_note"] == "探索性提示":
            conclusion = "观察到统计上可检测的处理差异，但未执行跨性状多重校正，且未确认预设主要终点，因此只能作为探索性提示。"
        elif detectable and assumptions_flagged:
            conclusion = "主模型提供了处理差异的统计证据，但自动诊断提示模型条件需要进一步核验；最终强度取决于协议规定的敏感性分析和专业判断。"
        elif detectable:
            conclusion = "在当前模型、样本和显著性规则下检测到处理差异；是否具有项目定义的实际意义以及哪种用量相对更好，仍需读取校正后的具体对比和区间。"
        else:
            conclusion = "未检出处理组差异；该结果不能写成各用量等效或没有影响。"
        lines.extend([f"- 规则化结论：{conclusion}", ""])

        lines.append(
            f"- 输出：`figures/{item['slug']}_distribution.png`、`figures/{item['slug']}_mean_ci.png`、"
            f"`figures/{item['slug']}_residuals.png`、`design_coverage_{item['slug']}.csv`、"
            f"`exclusions_{item['slug']}.csv`（若有排除）、`pairwise_{item['slug']}.csv`（若成功）。"
        )
        lines.append("")

    lines.extend(
        [
            "## 定稿前必查",
            "",
            "1. 核对预处理排除明细、区组/处理覆盖和每个处理的有效样本量。",
            "2. 读取两两比较原表，确认差值方向、置信区间和校正后结果；脚本不自动把最高原始均值称为最佳用量。",
            "3. 若运行了剂量模型，确认它是否预设；线性/曲率结果只适用于已测范围，不能外推最优点。",
            "4. 检查残差图、QQ 图、HC3 或协议规定的敏感性分析，必要时降低结论强度。",
            "5. 将统计显著与项目预先规定的实际意义分开表述，并限定设计、性状、品种、地点、年份和剂量范围。",
            "",
        ]
    )
    destination.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_config(config_path)
    data_cfg = config["data"]
    data_path = Path(str(data_cfg["path"]))
    if not data_path.is_absolute():
        data_path = (config_path.parent / data_path).resolve()
    if not data_path.is_file():
        stop(f"data file does not exist: {data_path}")

    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        stop(f"refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_dir / "config.used.json")

    source = read_table(data_path, data_cfg.get("sheet", 0))
    if source.columns.duplicated().any():
        stop("input contains duplicate column names; resolve the schema before analysis")
    required = {config["columns"]["k_rate"]} | {
        trait["column"] for trait in config["columns"]["traits"]
    }
    if config["columns"].get("block"):
        required.add(config["columns"]["block"])
    if config["columns"].get("unit_id"):
        required.add(config["columns"]["unit_id"])
    missing_columns = sorted(required - set(source.columns))
    if missing_columns:
        stop("input is missing configured columns: " + ", ".join(missing_columns))

    unit_duplicate_rows = 0
    if config["columns"].get("unit_id"):
        unit_column = config["columns"]["unit_id"]
        duplicate_mask = source[unit_column].notna() & source[unit_column].duplicated(keep=False)
        unit_duplicate_rows = int(duplicate_mask.sum())
        if unit_duplicate_rows:
            unit_audit = source.loc[duplicate_mask].copy()
            unit_audit.insert(0, "_source_row", np.arange(2, len(source) + 2)[duplicate_mask.to_numpy()])
            unit_audit.to_csv(output_dir / "unit_key_duplicates.csv", index=False, encoding="utf-8-sig")

    results = [
        analyze_trait(source, config, trait, index, output_dir, figures_dir)
        for index, trait in enumerate(config["columns"]["traits"])
    ]

    if config["analysis"]["multiple_traits"] == "holm":
        eligible = [item for item in results if not item["error"] and np.isfinite(item["p_raw"])]
        if eligible:
            adjusted = multipletests([item["p_raw"] for item in eligible], method="holm")[1]
            for item, adjusted_p in zip(eligible, adjusted):
                item["p_reported"] = float(adjusted_p)

    # Assign status before writing the overview table.
    for item in results:
        if item["error"]:
            item["status_note"] = "暂不能判断"
            continue
        detectable = np.isfinite(item["p_reported"]) and item["p_reported"] < config["analysis"]["alpha"]
        assumption_flag = (
            (np.isfinite(item["summary"]["levene_p"]) and item["summary"]["levene_p"] < config["analysis"]["alpha"])
            or (np.isfinite(item["summary"]["shapiro_p"]) and item["summary"]["shapiro_p"] < config["analysis"]["alpha"])
        )
        if detectable and len(results) > 1 and config["analysis"]["multiple_traits"] == "none":
            item["status_note"] = "探索性提示"
        elif detectable and assumption_flag:
            item["status_note"] = "有初步统计支持，需敏感性核验"
        elif detectable:
            item["status_note"] = "有统计支持"
        else:
            item["status_note"] = "未检出"

    write_report(output_dir / "report.md", data_path, config, results, output_dir)

    model_rows = []
    for item in results:
        if item["error"]:
            model_rows.append({"trait_column": item["column"], "status": item["error"]})
            continue
        summary = item["summary"]
        model_rows.append(
            {
                "trait_column": item["column"],
                "trait_label": item["label"],
                "unit": item["unit"],
                "design": config["design"],
                "formula": summary["formula"],
                "n": summary["n"],
                "F": summary["F"],
                "df_num": summary["df_num"],
                "df_den": summary["df_den"],
                "p_raw": summary["p_raw"],
                "p_reported": item["p_reported"],
                "partial_eta2": summary["partial_eta2"],
                "shapiro_p": summary["shapiro_p"],
                "levene_p": summary["levene_p"],
                "hc3_p": summary.get("hc3_p", float("nan")),
                "evidence_status": item["status_note"],
            }
        )
    pd.DataFrame(model_rows).to_csv(output_dir / "model_results.csv", index=False, encoding="utf-8-sig")

    manifests = []
    for item in results:
        if item["descriptive"] is not None:
            manifests.append(item["descriptive"])
    if manifests:
        pd.concat(manifests, ignore_index=True).to_csv(
            output_dir / "descriptives.csv", index=False, encoding="utf-8-sig"
        )

    try:
        openpyxl_version = importlib.metadata.version("openpyxl")
    except importlib.metadata.PackageNotFoundError:
        openpyxl_version = "not installed"
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_path": str(data_path),
        "source_sha256": sha256_file(data_path),
        "config_sha256": sha256_file(config_path),
        "source_rows": int(len(source)),
        "source_columns": int(len(source.columns)),
        "design": config["design"],
        "unit_id": config["columns"].get("unit_id"),
        "duplicate_unit_key_rows": unit_duplicate_rows,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "statsmodels": statsmodels.__version__,
        "matplotlib": matplotlib.__version__,
        "openpyxl": openpyxl_version,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Analysis outputs written to {output_dir}")


if __name__ == "__main__":
    main()
