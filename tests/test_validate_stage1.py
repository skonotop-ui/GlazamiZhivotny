#!/usr/bin/env python3
"""Негативные и позитивные тесты валидатора Stage 1 (tools/validate_stage1.py).

Тесты полностью синтетические: реальный отчёт брокера не требуется,
серверные параметры не выдумываются — проверяется только логика валидатора
(fail-closed: неизвестные/недостоверные данные не должны давать PASS).

Состав (15 тестов):
  * 1 позитивный  — полный валидный отчёт -> exit 0, "Stage 1: PASS";
  * 12 негативных — нарушение данных -> exit 2, ожидаемая причина BLOCKED
    (включая настоящий пустой файл и шаблон с заглушками NOT COLLECTED);
  * 2 на CLI      — некорректные аргументы -> exit 1.

Каждый негативный тест проверяет не только код выхода, но и конкретную
причину BLOCKED и отсутствие ложного PASS.

Запуск:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VALIDATOR = REPO_ROOT / "tools" / "validate_stage1.py"
TEMPLATE = REPO_ROOT / "docs" / "Stage1_Report_TEMPLATE.txt"

REQUIRED_SYMBOLS = ["EURUSD", "GBPJPY", "AUDCAD", "AUDNZD",
                    "NZDCAD", "EURCHF", "USDCAD", "XAUUSD"]


def build_report(
    *,
    so_mode: str = "PERCENT",
    so_level: str = "20.00%",
    loss: str = "2.0000",
    margin: str = "1.0000",
    missing: str = "0",
    collected: str = "100",
    broker: str = "RoboForex",
    trade_mode: str = "DEMO",
    symbols: list[str] | None = None,
    end_marker: bool = True,
) -> str:
    """Собирает отчёт в формате диагностического скрипта v1.25."""
    syms = REQUIRED_SYMBOLS if symbols is None else symbols
    lines = [
        "STAGE 1: ROBOFOREX PROCENT MT5 DIAGNOSTICS REPORT v1.25",
        "[1. ACCOUNT PARAMETERS]",
        f"Broker: {broker}",
        "Server: RoboForex-ProCent",
        "Account Login: 12345678",
        f"Trade Mode: {trade_mode}",
        "Currency: USD",
        "Margin Mode: HEDGING",
        "Leverage: 1:1000",
        "Balance: 1000.00",
        "Equity: 1000.00",
        f"Stop Out Mode: {so_mode}",
        f"Stop Out Level: {so_level}",
        "Margin Call Level: 100.00%",
        "Trade Allowed: YES",
        "EA Allowed: YES",
        "Terminal Build: 4755",
        "[2. SYMBOLS SPECIFICATIONS]",
    ]
    for sym in syms:
        lines.extend([
            f"--- {sym} ---",
            "Digits / Point: 5 / 0.00001",
            "Current Spread (pts): 8",
            "Volume Min / Step / Max: 0.01 / 0.01 / 50.00",
            "Contract Size: 100000.00",
            "Tick Size / Tick Value: 0.00001 / 1.00000",
            "Stops Level / Freeze Level (pts): 0 / 0",
            "Swaps (Long / Short): -0.50 / -0.10",
            "Filling Modes Bitmask: 3 [FOK IOC ]",
            "Execution Mode: MARKET",
            "Order Modes Bitmask: 15 [market limit stop stop-limit ]",
            f"Margin for MinLot (0.01): {margin} USD",
            f"Loss on MinLot at 200 pts SL: {loss} USD (test limit: 5.00 USD)",
        ])
    lines.extend([
        "[3. DATA COMPLETENESS]",
        f"Collected fields: {collected}",
        f"Missing fields: {missing}",
        "File write errors: 0",
    ])
    if end_marker:
        lines.append("END OF REPORT")
    return "\n".join(lines) + "\n"


class ValidatorTest(unittest.TestCase):
    def run_validator(self, report: str, *args: str) -> subprocess.CompletedProcess:
        """Запускает валидатор на переданном содержимом; temp-каталог удаляется."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "report.txt"
            path.write_text(report, encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(VALIDATOR), str(path), *args],
                capture_output=True, text=True,
            )

    def run_validator_on_file(self, path: Path, *args: str) -> subprocess.CompletedProcess:
        """Запускает валидатор на существующем файле (например, на шаблоне)."""
        return subprocess.run(
            [sys.executable, str(VALIDATOR), str(path), *args],
            capture_output=True, text=True,
        )

    def assert_blocked(self, result: subprocess.CompletedProcess, reason: str) -> None:
        """exit 2 + ожидаемая причина BLOCKED + отсутствие ложного PASS."""
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 2, output)
        self.assertIn("[BLOCKED]", result.stdout, output)
        self.assertIn(reason, result.stdout,
                      f"ожидалась причина {reason!r}:\n{result.stdout}")
        self.assertNotIn("Stage 1: PASS", result.stdout, output)

    # --- позитивный сценарий -------------------------------------------
    def test_full_valid_report_passes(self):
        result = self.run_validator(build_report())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Stage 1: PASS", result.stdout)
        self.assertNotIn("[BLOCKED]", result.stdout)

    # --- fail-closed: денежные значения --------------------------------
    def test_zero_loss_is_blocked(self):
        self.assert_blocked(self.run_validator(build_report(loss="0.0000")),
                            "не положителен/не конечен")

    def test_zero_margin_is_blocked(self):
        self.assert_blocked(self.run_validator(build_report(margin="0.0000")),
                            "маржа мин. лота не положительна")

    def test_risk_limit_exceeded_is_blocked(self):
        self.assert_blocked(self.run_validator(build_report(loss="200.0000")),
                            "превышает лимит")

    # --- fail-closed: Stop Out -----------------------------------------
    def test_money_stop_out_is_blocked(self):
        self.assert_blocked(self.run_validator(
            build_report(so_mode="MONEY", so_level="100.00 USD")),
            "Stop Out MONEY")

    # --- fail-closed: полнота отчёта -----------------------------------
    def test_missing_fields_counter_nonzero_is_blocked(self):
        self.assert_blocked(self.run_validator(build_report(missing="3")),
                            "Missing fields = 3")

    def test_zero_collected_counter_is_blocked(self):
        self.assert_blocked(self.run_validator(build_report(collected="0")),
                            "Collected fields <= 0")

    def test_not_collected_broker_is_blocked(self):
        self.assert_blocked(self.run_validator(build_report(broker="NOT COLLECTED")),
                            "Broker отсутствует или NOT COLLECTED")

    def test_missing_end_marker_is_blocked(self):
        self.assert_blocked(self.run_validator(build_report(end_marker=False)),
                            "END OF REPORT отсутствует")

    def test_missing_required_symbol_is_blocked(self):
        self.assert_blocked(self.run_validator(build_report(symbols=REQUIRED_SYMBOLS[:-1])),
                            "Обязательный символ XAUUSD отсутствует")

    def test_invalid_trade_mode_is_blocked(self):
        self.assert_blocked(self.run_validator(build_report(trade_mode="WEIRD")),
                            "Trade Mode 'WEIRD' недопустим")

    # --- аргументы CLI --------------------------------------------------
    def test_nan_risk_argument_is_rejected(self):
        result = self.run_validator(build_report(), "--risk", "nan")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("--risk", result.stderr)

    def test_zero_sl_points_argument_is_rejected(self):
        result = self.run_validator(build_report(), "--sl-points", "0")
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn("--sl-points", result.stderr)

    # --- пустой вход и шаблон с заглушками -------------------------------
    def test_empty_file_is_blocked(self):
        """Действительно пустой файл (0 байт) не может дать PASS."""
        self.assert_blocked(self.run_validator(""),
                            "Маркер END OF REPORT отсутствует")

    def test_template_with_placeholders_is_blocked(self):
        """Шаблон отчёта с NOT COLLECTED не является заполненным отчётом."""
        self.assert_blocked(self.run_validator_on_file(TEMPLATE),
                            "Счётчик Collected fields отсутствует")


if __name__ == "__main__":
    unittest.main(verbosity=2)
