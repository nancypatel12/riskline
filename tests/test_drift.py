import numpy as np
import pandas as pd
import pytest
import yaml

from riskline import data, drift
from riskline.drift import psi, report
from riskline.registry import Registry
from riskline.schema import FEATURES, PROTECTED, TARGET


def test_psi_zero_for_same_distribution():
    x = np.random.default_rng(0).normal(size=20_000)
    assert psi(x, x) < 1e-6


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref, cur = rng.normal(size=20_000), rng.normal(0.5, size=20_000)
    assert psi(ref, cur) > 0.2


def test_psi_handles_discrete_features():
    rng = np.random.default_rng(0)
    ref = rng.integers(-2, 3, 10_000)
    assert psi(ref, rng.integers(-2, 3, 10_000)) < 0.01
    assert psi(ref, np.clip(ref + 1, -2, 8)) > 0.2


def test_report_flags_only_shifted_feature():
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"a": rng.normal(size=5000), "b": rng.integers(0, 4, 5000)})
    cur = pd.DataFrame({"a": rng.normal(1.0, size=5000), "b": rng.integers(0, 4, 5000)})
    r = report(ref, cur).set_index("feature")
    assert r.loc["a", "status"] == "alert"
    assert r.loc["b", "status"] == "ok"


@pytest.mark.parametrize(
    ("options", "expected", "status"),
    [
        (["--fail-on-alert"], 0, "ok"),
        (["--version", "v1"], 0, "alert"),
        (["--version", "v1", "--fail-on-alert"], 1, "alert"),
    ],
)
def test_drift_cli(df, trained, cfg, tmp_path, monkeypatch, capsys, options, expected, status):
    monkeypatch.chdir(tmp_path)
    model, card, _ = trained
    registry = Registry(tmp_path / "models")
    registry.register(model, card, df[FEATURES].assign(limit_bal=1_000_000))
    assert registry.register(model, card, df[FEATURES]) == ("v2", True)
    config = {"registry": str(registry.root), "drift": cfg["drift"]}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    current = df if "--version" in options else df[FEATURES]
    path = tmp_path / "current.csv"
    current.to_csv(path, index=False)
    assert drift.main([str(path), *options]) == expected
    header, *rows = capsys.readouterr().out.splitlines()
    assert header.split() == ["feature", "psi", "ks", "status"]
    statuses = {row.split()[0]: row.split()[-1] for row in rows}
    assert set(statuses) == set(FEATURES)
    assert statuses["limit_bal"] == status


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [("age", 200, "outside"), (TARGET, 2, "labels must be 0/1")],
)
def test_drift_cli_rejects_bad_csv(df, tmp_path, capsys, column, value, message):
    path = tmp_path / "invalid.csv"
    df.assign(**{column: value}).to_csv(path, index=False)
    with pytest.raises(SystemExit) as exc:
        drift.main([str(path)])
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_drift_cli_rejects_small_csv(df, tmp_path, capsys):
    path = tmp_path / "small.csv"
    df.head(drift.MIN_ROWS - 1).to_csv(path, index=False)
    with pytest.raises(SystemExit) as exc:
        drift.main([str(path)])
    assert exc.value.code == 2
    assert "only 499 rows (< 500)" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [[], [TARGET], [*PROTECTED, TARGET]])
def test_validate_requires_only_features_outside_training(df, extra):
    current = df[[*FEATURES, *extra]]
    assert data.validate(current, training=False) is current


def test_validate_rejects_missing_feature_outside_training(df):
    with pytest.raises(data.DataValidationError, match="limit_bal"):
        data.validate(df.drop(columns="limit_bal"), training=False)


def test_validate_still_requires_labels_for_training(df):
    with pytest.raises(data.DataValidationError, match="missing columns"):
        data.validate(df.drop(columns=TARGET))


def test_validate_needs_both_classes_only_for_training(df):
    one_class = df.assign(**{TARGET: 0})
    with pytest.raises(data.DataValidationError, match="only one class"):
        data.validate(one_class)
    assert data.validate(one_class, training=False) is one_class
