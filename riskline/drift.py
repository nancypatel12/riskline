"""Per-feature drift: Population Stability Index and Kolmogorov-Smirnov."""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp

from riskline import data
from riskline.registry import Registry

EPS = 1e-6
DISCRETE = 20  # features with at most this many distinct values are binned by value
MIN_ROWS = 500  # smaller samples give false alarms


def psi(reference, current, bins: int = 10) -> float:
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    values = np.unique(ref)
    if len(values) <= DISCRETE:
        edges = np.concatenate([[-np.inf], (values[:-1] + values[1:]) / 2, [np.inf]])
    else:
        inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
        edges = np.concatenate([[-np.inf], inner, [np.inf]])
    r = np.histogram(ref, edges)[0] / len(ref) + EPS
    c = np.histogram(cur, edges)[0] / len(cur) + EPS
    return float(np.sum((c - r) * np.log(c / r)))


def report(reference: pd.DataFrame, current: pd.DataFrame, psi_warn=0.1, psi_alert=0.2, ks_alert=0.1) -> pd.DataFrame:
    rows = []
    for col in reference.columns:
        p = psi(reference[col], current[col])
        ks = float(ks_2samp(reference[col], current[col]).statistic)
        status = "alert" if p >= psi_alert or ks >= ks_alert else "warn" if p >= psi_warn else "ok"
        rows.append({"feature": col, "psi": round(p, 4), "ks": round(ks, 4), "status": status})
    return pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare a CSV with a registered training reference.")
    parser.add_argument("current", type=Path, help="current data in CSV format (model features required)")
    parser.add_argument("--version", help="registry version, e.g. v1 (default: production)")
    parser.add_argument("--fail-on-alert", action="store_true", help="exit 1 if any feature raises an alert")
    args = parser.parse_args(argv)
    if args.version is not None and not re.fullmatch(r"v[1-9][0-9]*", args.version):
        parser.error("--version must be a registry version such as v1")

    try:
        current = data.validate(pd.read_csv(args.current), MIN_ROWS, training=False)
        cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
        _, _, reference = Registry(cfg["registry"]).load(args.version)
        table = report(reference, current, **cfg["drift"])
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    print(table.to_string(index=False))
    return int(args.fail_on_alert and (table["status"] == "alert").any())


if __name__ == "__main__":
    raise SystemExit(main())
