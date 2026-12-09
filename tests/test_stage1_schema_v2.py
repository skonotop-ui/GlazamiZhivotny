"""Исполняемые тесты контракта SCHEMA 2 (см. docs/STAGE1_SCHEMA_V126.md).

Состояние: реализация SCHEMA 2 не начата, валидатор по-прежнему v1.25.
Поэтому тесты контракта помечены `expectedFailure` — они описывают требуемое
поведение и сейчас падают. Это не «зелёные тесты», это зафиксированные красные.

Два режима:

    python3 -m unittest tests.test_stage1_schema_v2
        контрактные тесты ожидаемо падают (показано «expected failures»),
        спецификационные проверки проходят. CI из-за этого остаётся зелёным.

    SCHEMA2_STRICT=1 python3 -m unittest tests.test_stage1_schema_v2
        expectedFailure снимается, и видно фактическое число падений — это и
        есть «ожидаемо красный прогон» после появления реализации.

Производственный код не меняется: тесты только запускают существующий
`tools/validate_stage1.py` через subprocess и читают его вывод.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VALIDATOR = REPO_ROOT / "tools" / "validate_stage1.py"

STRICT = os.environ.get("SCHEMA2_STRICT") == "1"


def pending(fn):
    """Контрактный тест: сейчас падает, после реализации должен проходить."""
    return fn if STRICT else unittest.expectedFailure(fn)


SYMBOLS = ["EURUSD", "GBPJPY", "AUDCAD", "AUDNZD",
           "NZDCAD", "EURCHF", "USDCAD", "XAUUSD"]

ACCOUNT_DEFAULT = [
    ("Broker", "RoboForex"),
    ("Server", "RoboForex-ProCent"),
    ("Account Login", "12345678"),
    ("Trade Mode", "DEMO"),
    ("Currency", "USD"),
    ("Margin Mode", "HEDGING"),
    ("Leverage", "1:1000"),
    ("Balance", "1000.00"),
    ("Equity", "1000.00"),
    ("Margin Used", "0.00 USD"),
    ("Free Margin", "1000.00 USD"),
    ("Stop Out Mode", "PERCENT"),
    ("Stop Out Level", "20.00%"),
    ("Margin Call Level", "50.00%"),
    ("Trade Allowed", "YES"),
    ("EA Allowed", "YES"),
    ("Terminal Build", "4260"),
]

SYMBOL_DEFAULT = [
    ("Digits / Point", "5 / 0.00001"),
    ("Current Spread (pts)", "12"),
    ("Volume Min / Step / Max", "0.01 / 0.01 / 50.00"),
    ("Contract Size", "100000.00"),
    ("Tick Size / Tick Value", "0.00001 / 1.00000"),
    ("Stops Level / Freeze Level (pts)", "0 / 0"),
    ("Swaps (Long / Short)", "-1.20 / -0.80"),
    ("Filling Modes Bitmask", "1 [FOK]"),
    ("Execution Mode", "MARKET"),
    ("Order Modes Bitmask", "3 [GTC|LIMIT]"),
    ("Margin for MinLot (0.01)", "1.0000 USD"),
    ("Loss on MinLot at 200 pts SL", "2.0000 USD"),
]


def _lines(pairs, overrides=None, drop=()):
    overrides = overrides or {}
    out = []
    for label, value in pairs:
        if label in drop:
            continue
        out.append("%s: %s" % (label, overrides.get(label, value)))
    return out


def build_report(schema="2", marker_count=1, marker_after_account=False,
                 account_overrides=None, account_drop=(), extra_account=(),
                 symbol_overrides=None, symbol_drop=()):
    """Собирает отчёт в формате скрипта Stage_1_Broker_Diagnostics.mq5."""
    body = []
    body.append("==================================================")
    body.append("STAGE 1: ROBOROFOREX PROCENT MT5 DIAGNOSTICS REPORT")
    if schema is not None and not marker_after_account:
        for _ in range(marker_count):
            body.append("STAGE1_SCHEMA: %s" % schema)
    body.append("Note: FACTS ONLY. No PASS/FAIL verdict in this report.")
    body.append("==================================================")

    body.append("")
    body.append("[1. ACCOUNT PARAMETERS]")
    body.extend(_lines(ACCOUNT_DEFAULT, account_overrides, account_drop))
    if schema is not None and marker_after_account:
        body.insert(body.index("[1. ACCOUNT PARAMETERS]") + 2,
                    "STAGE1_SCHEMA: %s" % schema)
    body.extend(extra_account)

    body.append("")
    body.append("[2. SYMBOLS SPECIFICATIONS]")
    for sym in SYMBOLS:
        body.append("")
        body.append("--- %s ---" % sym)
        body.extend(_lines(SYMBOL_DEFAULT, symbol_overrides, symbol_drop))

    body.append("")
    body.append("[3. DATA COMPLETENESS]")
    body.append("Collected fields: 120")
    body.append("Missing fields: 0")
    body.append("File write errors: 0")
    body.append("")
    body.append("==================================================")
    body.append("END OF REPORT")
    return "\n".join(body) + "\n"


class ContractTest(unittest.TestCase):
    """Требуемое поведение валидатора после реализации SCHEMA 2."""

    def run_validator(self, text, *args):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                         encoding="utf-8") as fh:
            fh.write(text)
            path = fh.name
        try:
            return subprocess.run(
                [sys.executable, str(VALIDATOR), path, *args],
                capture_output=True, text=True)
        finally:
            os.unlink(path)

    def assert_blocked(self, proc, rule, needle=None):
        """Блокировка обязана нести идентификатор правила S2-*.

        Без него тест проходил бы на любом отказе v1.25 по другой причине —
        это был бы ложный зелёный.
        """
        self.assertEqual(proc.returncode, 2,
                         "ожидался BLOCKED (код 2):\n" + proc.stdout + proc.stderr)
        self.assertNotIn("Stage 2: РАЗРЕШЁН", proc.stdout)
        self.assertIn(rule, proc.stdout,
                      "в выводе нет идентификатора правила %s" % rule)
        if needle:
            self.assertIn(needle, proc.stdout)

    def assert_passes(self, proc):
        self.assertEqual(proc.returncode, 0,
                         proc.stdout + proc.stderr)

    # ------------------------------------------------ версия (S2-V01..V04)
    @pending
    def test_s2_v01_marker_missing(self):
        self.assert_blocked(self.run_validator(build_report(schema=None)),
                            "S2-V01", "STAGE1_SCHEMA")

    @pending
    def test_s2_v01_marker_duplicated(self):
        text = build_report(marker_count=2)
        self.assert_blocked(self.run_validator(text), "S2-V01", "STAGE1_SCHEMA")

    @pending
    def test_s2_v02_marker_after_account(self):
        text = build_report(marker_after_account=True)
        self.assert_blocked(self.run_validator(text), "S2-V02", "STAGE1_SCHEMA")

    @pending
    def test_s2_v03_marker_not_integer(self):
        self.assert_blocked(self.run_validator(build_report(schema="two")),
                            "S2-V03", "STAGE1_SCHEMA")

    @pending
    def test_s2_v04_old_version(self):
        self.assert_blocked(self.run_validator(build_report(schema="1")),
                            "S2-V04", "устаревш")

    @pending
    def test_s2_v04_unknown_version(self):
        self.assert_blocked(self.run_validator(build_report(schema="3")),
                            "S2-V04", "неизвестн")

    def test_s2_v04_current_version_passes(self):
        # отчёт, соответствующий контракту, не должен отвергаться ни до, ни после
        self.assert_passes(self.run_validator(build_report(schema="2")))

    # ------------------------------------------- обязательные поля (S2-F01..)
    @pending
    def test_s2_f01_margin_call_level_required(self):
        text = build_report(account_drop=("Margin Call Level",))
        self.assert_blocked(self.run_validator(text), "S2-F01", "Margin Call Level")

    @pending
    def test_s2_f01_trade_and_ea_allowed_required(self):
        text = build_report(account_drop=("Trade Allowed", "EA Allowed"))
        self.assert_blocked(self.run_validator(text), "S2-F01", "EA Allowed")

    @pending
    def test_s2_f01_swaps_required(self):
        text = build_report(symbol_drop=("Swaps (Long / Short)",))
        self.assert_blocked(self.run_validator(text), "S2-F01", "Swaps")

    @pending
    def test_s2_f02_trade_mode_enum(self):
        text = build_report(account_overrides={"Trade Mode": "DEMON"})
        self.assert_blocked(self.run_validator(text), "S2-F02", "Trade Mode")

    @pending
    def test_s2_f03_leverage_zero(self):
        text = build_report(account_overrides={"Leverage": "1:0"})
        self.assert_blocked(self.run_validator(text), "S2-F03", "Leverage")

    @pending
    def test_s2_f04_filling_bitmask_out_of_range(self):
        text = build_report(symbol_overrides={
            "Filling Modes Bitmask": "8 [INVALID]"})
        self.assert_blocked(self.run_validator(text), "S2-F04", "Filling")

    @pending
    def test_s2_f05_margin_currency_mismatch(self):
        text = build_report(symbol_overrides={
            "Margin for MinLot (0.01)": "1.0000 EUR"})
        self.assert_blocked(self.run_validator(text), "S2-F05", "валют")

    # ------------------------------------------------- маржа (S2-M01..M05)
    @pending
    def test_s2_m01_margin_used_not_collected(self):
        text = build_report(account_overrides={"Margin Used": "NOT COLLECTED"})
        self.assert_blocked(self.run_validator(text), "S2-M01", "Margin Used")

    @pending
    def test_s2_m02_free_margin_inconsistent(self):
        text = build_report(account_overrides={
            "Margin Used": "400.00 USD", "Free Margin": "999.00 USD"})
        self.assert_blocked(self.run_validator(text), "S2-M02", "Free Margin")

    @pending
    def test_s2_m03_money_stop_out_blocks_automated_admission(self):
        text = build_report(account_overrides={
            "Stop Out Mode": "MONEY", "Stop Out Level": "100.00 USD"})
        self.assert_blocked(self.run_validator(text), "S2-M03", "MONEY")

    @pending
    def test_s2_m04_stop_out_zero(self):
        text = build_report(account_overrides={"Stop Out Level": "0.00%"})
        self.assert_blocked(self.run_validator(text), "S2-M04", "Stop Out")

    @pending
    def test_s2_m04_stop_out_hundred(self):
        text = build_report(account_overrides={"Stop Out Level": "100.00%"})
        self.assert_blocked(self.run_validator(text), "S2-M04", "Stop Out")

    @pending
    def test_s2_m05_reserve_threshold_above_hundred(self):
        # k*S >= 100: при k = 1 и S = 100 уровень запаса недостижим по политике
        text = build_report(account_overrides={"Stop Out Level": "100.00%"})
        self.assert_blocked(self.run_validator(text), "S2-M05", "Stop Out")

    @pending
    def test_s2_m06_margin_at_exact_ceiling_blocked(self):
        # E = 1000, S = 25 %, k = 1 -> потолок ровно 4000; равенство блокируется
        text = build_report(account_overrides={
            "Equity": "1000.00", "Stop Out Level": "25.00%",
            "Margin Used": "4000.00 USD", "Free Margin": "-3000.00 USD"})
        self.assert_blocked(self.run_validator(text), "S2-L02", "Stop Out")

    # --------------------------------------------- разделение (S2-R01..R02)
    @pending
    def test_s2_r01_no_stage2_permission_string(self):
        proc = self.run_validator(build_report(schema="2"))
        self.assertNotIn("Stage 2: РАЗРЕШЁН", proc.stdout)
        self.assertNotIn("РАЗРЕШЁН", proc.stdout)

    @pending
    def test_s2_r02_admission_not_evaluated(self):
        proc = self.run_validator(build_report(schema="2"))
        self.assertIn("ADMISSION: NOT EVALUATED HERE", proc.stdout)

    # ---------------------------------------------- плечо (S2-L03, без порога)
    @pending
    def test_s2_l03_leverage_500_not_blocked_by_constant(self):
        text = build_report(account_overrides={"Leverage": "1:500"})
        self.assert_passes(self.run_validator(text))


class SpecNumbersTest(unittest.TestCase):
    """Проверки чисел из docs/STAGE1_MARGIN_MATH.md.

    Это не тесты валидатора: они фиксируют арифметику спецификации, чтобы
    правка документа не разошлась с его же примерами.
    """

    def ceiling(self, equity, stop_out_percent, k):
        return Decimal(100) * Decimal(equity) / (
            Decimal(k) * Decimal(stop_out_percent))

    def test_ceiling_integer_example_is_exact(self):
        self.assertEqual(self.ceiling(1000, 25, 1), Decimal(4000))

    def test_margin_at_ceiling_equals_threshold(self):
        cap = self.ceiling(1000, 25, 1)
        self.assertFalse(Decimal(4000) < cap, "равенство не проходит строгое <")

    def test_margin_below_ceiling_passes(self):
        cap = self.ceiling(1000, 25, 1)
        self.assertTrue(Decimal(3000) < cap)
        self.assertTrue(Decimal("3000") / Decimal(4000) == Decimal("0.75"))

    def test_previous_example_3333_33_is_below_ceiling(self):
        cap = self.ceiling(1000, 20, "1.5")
        self.assertTrue(Decimal("3333.33") < cap,
                        "3333.33 ниже потолка 10000/3 и обязан проходить")
        level = Decimal(1000) / Decimal("3333.33") * Decimal(100)
        self.assertGreater(level, Decimal(30))
        self.assertLess(level - Decimal(30), Decimal("0.001"))


if __name__ == "__main__":
    unittest.main()
