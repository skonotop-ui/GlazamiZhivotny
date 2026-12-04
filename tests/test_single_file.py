"""Одиночный файл должен совпадать с пакетом: иначе это не «тот же код», а копия.

Проверяется три вещи:
  * glazami_single.py актуален (сборка из текущего пакета не меняет файл);
  * импорт одиночного файла не ломается и не тянет pytest;
  * бэктест через оба пути даёт одинаковые деньги до последнего знака.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SINGLE = ROOT / "glazami_single.py"


def _load_single():
    spec = importlib.util.spec_from_file_location("glazami_single_under_test", SINGLE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_single_file_is_up_to_date_with_package():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import build_single
    finally:
        sys.path.pop(0)
    generated = build_single.build()
    assert build_single.check(generated) == []
    assert generated.strip() == SINGLE.read_text(encoding="utf-8").strip(), (
        "glazami_single.py устарел: запустите python scripts/build_single.py"
    )


def test_single_file_runs_without_pytest():
    module = _load_single()
    # pytest в файле — только собственный шим, а не настоящий модуль
    assert type(module.pytest).__name__ == "_PytestShim"
    source = SINGLE.read_text(encoding="utf-8")
    assert "import pytest" not in source
    assert callable(module.selftest)
    tests = [n for n in dir(module) if n.startswith("test_")]
    assert len(tests) >= 70


def test_single_file_matches_package_backtest():
    import glazami as package

    single = _load_single()
    params = dict(signal="breakout", lookbacks=(20, 60, 120, 250), stop_atr=10.0)
    risk = dict(daily_loss_limit=None)
    bt = dict(execution_delay=2)

    left = package.run_backtest(
        package.synthetic_market_data(n_days=700, n_instruments=4, seed=5),
        package.StrategyParams(**params),
        package.RiskParams(**risk),
        package.BacktestParams(**bt),
    )
    right = single.run_backtest(
        single.synthetic_market_data(n_days=700, n_instruments=4, seed=5),
        single.StrategyParams(**params),
        single.RiskParams(**risk),
        single.BacktestParams(**bt),
    )
    assert len(left.trades) == len(right.trades)
    assert np.allclose(left.equity.to_numpy(), right.equity.to_numpy(), rtol=1e-12)
    assert np.allclose(left.trades["net_pnl"].to_numpy(), right.trades["net_pnl"].to_numpy(), rtol=1e-12)
    assert np.allclose(left.heat_correlated.to_numpy(), right.heat_correlated.to_numpy(), rtol=1e-12)


def test_build_refuses_module_with_import_missing_from_header():
    """Сборка должна падать, если тест/модуль импортирует то, чего нет в шапке.

    Именно так ломался selftest: тест использовал io.StringIO, а в шапке
    одиночного файла этого импорта не было — NameError только при запуске.
    """
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import build_single
    finally:
        sys.path.pop(0)

    sources = {"glazami/fake.py": "import socket\n"}
    problems = build_single.check(build_single.build(), sources)
    assert not any("шапке" in p for p in problems)
    build_single._HEADER_NAMES = build_single._stdlib_imports("import argparse\n")
    try:
        problems = build_single.check(build_single.build(), sources)
    finally:
        build_single._HEADER_NAMES = None
    assert any("шапке" in p for p in problems), problems
