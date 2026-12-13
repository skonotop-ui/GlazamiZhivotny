"""Исполняемые тесты контракта SCHEMA 2 (см. docs/STAGE1_SCHEMA_V126.md).

Состояние: SCHEMA 2 реализована в `tools/validate_stage1_v126.py`; v1.25
(`tools/validate_stage1.py`) не изменяется и остаётся доступной как прежняя версия.
Пометок `expectedFailure` нет: каждый тест описывает действующее поведение и
обязан проходить.

    python3 -m unittest tests.test_stage1_schema_v2
        контрактные и спецификационные тесты, все зелёные.

Тесты запускают валидатор через subprocess и читают его вывод; сами правила
проверяются по коду валидатора, а не по тексту этого файла.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VALIDATOR = REPO_ROOT / "tools" / "validate_stage1_v126.py"

# Реализация SCHEMA 2 есть (tools/validate_stage1_v126.py), поэтому пометок
# expectedFailure больше нет: контрактные тесты обязаны проходить.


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


def _lines(pairs, overrides=None, drop=(), currency="USD"):
    overrides = overrides or {}
    out = []
    for label, value in pairs:
        if label in drop:
            continue
        value = overrides.get(label, value)
        if currency != "USD":
            value = value.replace("USD", currency)
        out.append("%s: %s" % (label, value))
    return out


def build_report(schema="2", marker_count=1, marker_after_account=False,
                 account_overrides=None, account_drop=(), extra_account=(),
                 symbol_overrides=None, symbol_drop=(), currency="USD"):
    """Собирает отчёт в формате скрипта Stage_1_Broker_Diagnostics.mq5."""
    account_lines = _lines(ACCOUNT_DEFAULT, account_overrides, account_drop, currency)
    symbol_lines = _lines(SYMBOL_DEFAULT, symbol_overrides, symbol_drop, currency)

    def _counters(lines, copies=1):
        collected = sum(1 for line in lines
                        if not line.split(": ", 1)[1].upper().startswith("NOT COLLECTED"))
        return collected * copies, (len(lines) - collected) * copies

    collected, missing = _counters(account_lines)
    sym_collected, sym_missing = _counters(symbol_lines, len(SYMBOLS))
    collected += sym_collected
    missing += sym_missing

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
    body.extend(account_lines)
    if schema is not None and marker_after_account:
        body.insert(body.index("[1. ACCOUNT PARAMETERS]") + 2,
                    "STAGE1_SCHEMA: %s" % schema)
    body.extend(extra_account)

    body.append("")
    body.append("[2. SYMBOLS SPECIFICATIONS]")
    for sym in SYMBOLS:
        body.append("")
        body.append("--- %s ---" % sym)
        body.extend(symbol_lines)

    body.append("")
    body.append("[3. DATA COMPLETENESS]")
    body.append("Collected fields: %d" % collected)
    body.append("Missing fields: %d" % missing)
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
    def test_s2_v01_marker_missing(self):
        self.assert_blocked(self.run_validator(build_report(schema=None)),
                            "S2-V01", "STAGE1_SCHEMA")

    def test_s2_v01_marker_duplicated(self):
        text = build_report(marker_count=2)
        self.assert_blocked(self.run_validator(text), "S2-V01", "STAGE1_SCHEMA")

    def test_s2_v02_marker_after_account(self):
        text = build_report(marker_after_account=True)
        self.assert_blocked(self.run_validator(text), "S2-V02", "STAGE1_SCHEMA")

    def test_s2_v03_marker_not_integer(self):
        self.assert_blocked(self.run_validator(build_report(schema="two")),
                            "S2-V03", "STAGE1_SCHEMA")

    def test_s2_v04_old_version(self):
        self.assert_blocked(self.run_validator(build_report(schema="1")),
                            "S2-V04", "устаревш")

    def test_s2_v04_unknown_version(self):
        self.assert_blocked(self.run_validator(build_report(schema="3")),
                            "S2-V04", "неизвестн")

    def test_s2_v04_current_version_passes(self):
        # отчёт, соответствующий контракту, не должен отвергаться ни до, ни после
        self.assert_passes(self.run_validator(build_report(schema="2")))

    # ------------------------------------------- обязательные поля (S2-F01..)
    def test_s2_f01_margin_call_level_required(self):
        text = build_report(account_drop=("Margin Call Level",))
        self.assert_blocked(self.run_validator(text), "S2-F01", "Margin Call Level")

    def test_s2_f01_trade_and_ea_allowed_required(self):
        text = build_report(account_drop=("Trade Allowed", "EA Allowed"))
        self.assert_blocked(self.run_validator(text), "S2-F01", "EA Allowed")

    def test_s2_f01_swaps_required(self):
        text = build_report(symbol_drop=("Swaps (Long / Short)",))
        self.assert_blocked(self.run_validator(text), "S2-F01", "Swaps")

    def test_s2_f02_trade_mode_enum(self):
        text = build_report(account_overrides={"Trade Mode": "DEMON"})
        self.assert_blocked(self.run_validator(text), "S2-F02", "Trade Mode")

    def test_s2_f03_leverage_zero(self):
        text = build_report(account_overrides={"Leverage": "1:0"})
        self.assert_blocked(self.run_validator(text), "S2-F03", "Leverage")

    def test_s2_f04_filling_bitmask_out_of_range(self):
        text = build_report(symbol_overrides={
            "Filling Modes Bitmask": "8 [INVALID]"})
        self.assert_blocked(self.run_validator(text), "S2-F04", "Filling")

    def test_s2_f05_margin_currency_mismatch(self):
        text = build_report(symbol_overrides={
            "Margin for MinLot (0.01)": "1.0000 EUR"})
        self.assert_blocked(self.run_validator(text), "S2-F05", "валют")

    # ------------------------------------------------- маржа (S2-M01..M05)
    def test_s2_m01_margin_used_not_collected(self):
        text = build_report(account_overrides={"Margin Used": "NOT COLLECTED"})
        self.assert_blocked(self.run_validator(text), "S2-M01", "Margin Used")

    def test_s2_m02_free_margin_inconsistent(self):
        text = build_report(account_overrides={
            "Margin Used": "400.00 USD", "Free Margin": "999.00 USD"})
        self.assert_blocked(self.run_validator(text), "S2-M02", "Free Margin")

    def test_s2_m03_money_stop_out_blocks_automated_admission(self):
        text = build_report(account_overrides={
            "Stop Out Mode": "MONEY", "Stop Out Level": "100.00 USD"})
        self.assert_blocked(self.run_validator(text), "S2-M03", "MONEY")

    def test_s2_m04_stop_out_zero(self):
        text = build_report(account_overrides={"Stop Out Level": "0.00%"})
        self.assert_blocked(self.run_validator(text), "S2-M04", "Stop Out")

    def test_s2_m04_stop_out_hundred(self):
        text = build_report(account_overrides={"Stop Out Level": "100.00%"})
        self.assert_blocked(self.run_validator(text), "S2-M04", "Stop Out")

    def test_s2_m05_reserve_threshold_above_hundred(self):
        # k*S >= 100: при k = 1 и S = 100 уровень запаса недостижим по политике
        text = build_report(account_overrides={"Stop Out Level": "100.00%"})
        self.assert_blocked(self.run_validator(text), "S2-M05", "Stop Out")

    def test_s2_m06_margin_at_exact_ceiling_blocked(self):
        # E = 1000, S = 25 %, k = 1 -> потолок ровно 4000.
        # Маржа ног 8 x 1.00 = 8.00, значит M_used = 3992.00 даёт equality 4000.00.
        # k передаётся явно: по умолчанию 1.5, и тогда это уже превышение, а не равенство.
        text = build_report(account_overrides={
            "Equity": "1000.00", "Stop Out Level": "25.00%",
            "Margin Used": "3992.00 USD", "Free Margin": "-2992.00 USD"})
        proc = self.run_validator(text, "--reserve-k", "1")
        self.assert_blocked(proc, "S2-L02", "потолок 4000.00")
        self.assertIn("4000.00", proc.stdout)

    def test_s2_m06_margin_below_ceiling_passes(self):
        # На цент ниже потолка — условие A выполнено строго, блокировки нет.
        text = build_report(account_overrides={
            "Equity": "1000.00", "Stop Out Level": "25.00%",
            "Margin Used": "3991.99 USD", "Free Margin": "-2991.99 USD"})
        self.assert_passes(self.run_validator(text, "--reserve-k", "1"))

    def test_s2_m07_contract_example_numbers(self):
        # Численный пример из §7 контракта: E = 1000, S = 20 %, k = 1.5.
        # Потолок 100·E/(k·S) = 10000/3 = 3333.3333…; маржа ног 8 x 1.00 = 8.00,
        # поэтому сумма M_used + M_new задаётся значением Margin Used.
        # Прогон 1: 3325.33 + 8.00 = 3333.33 < потолка -> проходит.
        # Прогон 2: 3325.34 + 8.00 = 3333.34 > потолка -> блокируется с S2-L02.
        # Назначение теста — трассировка числа из документа, а не новое
        # поведение: прохождение ниже потолка уже проверено в S2-M06.
        below = build_report(account_overrides={
            "Equity": "1000.00", "Stop Out Level": "20.00%",
            "Margin Used": "3325.33 USD", "Free Margin": "-2325.33 USD"})
        self.assert_passes(self.run_validator(below, "--reserve-k", "1.5"))

        above = build_report(account_overrides={
            "Equity": "1000.00", "Stop Out Level": "20.00%",
            "Margin Used": "3325.34 USD", "Free Margin": "-2325.34 USD"})
        proc = self.run_validator(above, "--reserve-k", "1.5")
        self.assert_blocked(proc, "S2-L02", "потолок 3333.33")


    # ------------------------------- дефекты, найденные при аудите v1.26
    def test_s2_r04_sl_points_argument_is_used(self):
        # отчёт посчитан при SL 200, аргумент требует 150 -> расхождение
        proc = self.run_validator(build_report(), "--sl-points", "150")
        self.assert_blocked(proc, "S2-R04", "--sl-points")

    def test_s2_r04_matching_sl_points_passes(self):
        self.assert_passes(self.run_validator(build_report(), "--sl-points", "200"))

    def test_s2_f06_margin_call_level_not_numeric(self):
        text = build_report(account_overrides={"Margin Call Level": "abc"})
        self.assert_blocked(self.run_validator(text), "S2-F06", "Margin Call Level")

    def test_s2_f06_margin_call_level_wrong_suffix(self):
        text = build_report(account_overrides={"Margin Call Level": "50.00 USD"})
        self.assert_blocked(self.run_validator(text), "S2-F06", "Margin Call Level")

    def test_s2_f06_swaps_not_numeric(self):
        text = build_report(symbol_overrides={"Swaps (Long / Short)": "abc / def"})
        self.assert_blocked(self.run_validator(text), "S2-F06", "Swaps")

    def test_s2_f03_account_login_must_be_integer(self):
        text = build_report(account_overrides={"Account Login": "1234.5"})
        self.assert_blocked(self.run_validator(text), "S2-F03", "Account Login")

    def test_s2_f03_stop_out_malformed_single_id(self):
        # A11: ошибка разбора числа — всегда S2-F03, независимо от наличия "%"
        for raw in ("20", "20 %", "20,00%", "abc%"):
            text = build_report(account_overrides={"Stop Out Level": raw})
            proc = self.run_validator(text)
            self.assert_blocked(proc, "S2-F03", "Stop Out")
            self.assertNotIn("[S2-F05] Stop Out", proc.stdout,
                             "Stop Out не должен уходить в S2-F05: %r" % raw)

    def test_s2_p01_trade_allowed_no_blocks(self):
        text = build_report(account_overrides={"Trade Allowed": "NO"})
        self.assert_blocked(self.run_validator(text), "S2-P01", "Trade Allowed")

    def test_s2_p02_ea_allowed_no_blocks(self):
        text = build_report(account_overrides={"EA Allowed": "NO"})
        self.assert_blocked(self.run_validator(text), "S2-P02", "EA Allowed")

    # ------------------------------- аргументы --risk и --reserve-k (D1)
    def test_risk_limit_equality_passes(self):
        # Убыток мин. лота 2.00 при лимите ровно 2: условие строгое (lval > risk),
        # поэтому равенство не блокирует.
        self.assert_passes(self.run_validator(build_report(), "--risk", "2"))

    def test_risk_limit_below_loss_blocks(self):
        self.assert_blocked(self.run_validator(build_report(), "--risk", "1.99"),
                            "S2-R03", "лимит 1.99")

    def test_risk_limit_changes_outcome(self):
        # Один и тот же отчёт: при лимите 5 проходит, при лимите 1 блокируется.
        report = build_report()
        self.assert_passes(self.run_validator(report, "--risk", "5"))
        self.assert_blocked(self.run_validator(report, "--risk", "1"), "S2-R03")

    def test_risk_argument_invalid_rejected(self):
        for bad in ("0", "-1", "nan", "inf"):
            proc = self.run_validator(build_report(), "--risk", bad)
            self.assertTrue(proc.stdout or proc.stderr,
                            "--risk %s: пустой вывод" % bad)
            self.assertEqual(proc.returncode, 1,
                             "--risk %s: ожидался код 1 (аргумент), получен %d:\n%s"
                             % (bad, proc.returncode, proc.stdout + proc.stderr))
            self.assertIn("--risk", proc.stderr)
            self.assertNotIn("[BLOCKED]", proc.stdout,
                             "--risk %s: аргумент не должен выглядеть как дефект отчёта" % bad)

    def test_reserve_k_argument_invalid_rejected(self):
        for bad in ("0.99", "0", "-2", "nan"):
            proc = self.run_validator(build_report(), "--reserve-k", bad)
            self.assertEqual(proc.returncode, 1,
                             "--reserve-k %s: ожидался код 1, получен %d:\n%s"
                             % (bad, proc.returncode, proc.stdout + proc.stderr))
            self.assertIn("--reserve-k", proc.stderr)
            self.assertNotIn("[BLOCKED]", proc.stdout)

    def test_reserve_k_changes_outcome(self):
        # E = 1000, S = 20 %, M_used + M_new = 3008:
        #   k = 1.5 -> потолок 3333.33 -> проходит;
        #   k = 2   -> потолок 2000.00 -> блокируется.
        text = build_report(account_overrides={
            "Equity": "1000.00", "Stop Out Level": "20.00%",
            "Margin Used": "3000.00 USD", "Free Margin": "-2000.00 USD"})
        self.assert_passes(self.run_validator(text, "--reserve-k", "1.5"))
        proc = self.run_validator(text, "--reserve-k", "2")
        self.assert_blocked(proc, "S2-L02", "k = 2")

    # ------------------------------- одно сообщение на один дефект (D5)
    def test_missing_value_reported_once(self):
        # NOT COLLECTED не должно давать и «не собрано», и «не разобран».
        text = build_report(symbol_overrides={"Loss on MinLot at 200 pts SL":
                                              "NOT COLLECTED"})
        proc = self.run_validator(text)
        self.assert_blocked(proc, "S2-F01", "не собрано")
        lines = [l for l in proc.stdout.split("\n")
                 if "[S2-F01]" in l and "EURUSD" in l and "Loss on MinLot" in l]
        self.assertEqual(len(lines), 1,
                         "на один дефект ожидалось одно сообщение, получено:\n"
                         + "\n".join(lines))

    def test_s2_l02_message_uses_account_currency(self):
        text = build_report(currency="EUR", account_overrides={
            "Stop Out Level": "25.00%", "Margin Used": "4000.00 EUR",
            "Free Margin": "-3000.00 EUR"})
        proc = self.run_validator(text)
        self.assert_blocked(proc, "S2-L02", "EUR")
        self.assertNotIn("USD", proc.stdout)

    # ------------------------------- целостность (S2-S01, A1/A12/счётчики)
    def test_s2_s01_missing_account_heading(self):
        text = build_report().replace("[1. ACCOUNT PARAMETERS]\n", "")
        self.assert_blocked(self.run_validator(text), "S2-S01", "[1. ACCOUNT")

    def test_s2_s01_missing_symbols_heading(self):
        text = build_report().replace("[2. SYMBOLS SPECIFICATIONS]\n", "")
        self.assert_blocked(self.run_validator(text), "S2-S01", "[2. SYMBOLS")

    def test_s2_s01_duplicate_heading(self):
        text = build_report().replace("[3. DATA COMPLETENESS]",
                                      "[3. DATA COMPLETENESS]\n[3. DATA COMPLETENESS]")
        self.assert_blocked(self.run_validator(text), "S2-S01", "ровно один")

    def test_s2_s01_collected_counter_must_match_body(self):
        text = build_report().replace("Collected fields: 113", "Collected fields: 0")
        self.assert_blocked(self.run_validator(text), "S2-S01", "по телу отчёта")

    def test_s2_s01_missing_counter_must_match_body(self):
        text = build_report().replace("Missing fields: 0", "Missing fields: 3")
        self.assert_blocked(self.run_validator(text), "S2-S01", "по телу отчёта")

    # ------------------------------- дубли (S2-S02, A7/A8)
    def test_s2_s02_duplicate_account_field(self):
        text = build_report().replace("Equity: 1000.00",
                                      "Equity: 1000.00\nEquity: 99999.00")
        self.assert_blocked(self.run_validator(text), "S2-S02", "Equity")

    def test_s2_s02_duplicate_identical_values_blocked(self):
        # даже одинаковые значения — BLOCKED: значение не выбирается
        text = build_report().replace("Equity: 1000.00",
                                      "Equity: 1000.00\nEquity: 1000.00")
        self.assert_blocked(self.run_validator(text), "S2-S02", "Equity")

    def test_s2_s02_duplicate_symbol_block(self):
        base = build_report()
        tail = base.split("--- EURUSD ---")[1].split("\n--- ")[0]
        text = base + "\n--- EURUSD ---" + tail
        self.assert_blocked(self.run_validator(text), "S2-S02", "EURUSD")

    def test_s2_s02_duplicate_symbol_field(self):
        text = build_report().replace(
            "Loss on MinLot at 200 pts SL: 2.0000 USD",
            "Loss on MinLot at 200 pts SL: 2.0000 USD\n"
            "Loss on MinLot at 200 pts SL: 2.0000 USD")
        self.assert_blocked(self.run_validator(text), "S2-S02", "Loss on MinLot")

    # ------------------------------- валюта денежных полей (S2-C01, A4)
    def test_s2_c01_account_money_without_currency(self):
        text = build_report(account_overrides={"Margin Used": "0.00"})
        proc = self.run_validator(text)
        self.assert_blocked(proc, "S2-C01", "без кода валюты")
        self.assertNotIn("в 0, а валюта", proc.stdout,
                         "сообщение не должно выглядеть как расхождение валют")

    def test_s2_c01_symbol_money_without_currency(self):
        text = build_report(symbol_overrides={"Margin for MinLot (0.01)": "1.0000"})
        self.assert_blocked(self.run_validator(text), "S2-C01", "Margin for MinLot")

    # ------------------------------- минимальный лот (A9)
    def test_s2_f04_lot_suffix_must_match_volume_min(self):
        text = build_report().replace("Margin for MinLot (0.01):",
                                      "Margin for MinLot (0.02):")
        self.assert_blocked(self.run_validator(text), "S2-F04", "не совпадает")

    # ------------------------------- позиция маркера (A10)
    def test_s2_v02_broker_in_first_line(self):
        text = "Broker: RoboForex\n" + build_report()
        self.assert_blocked(self.run_validator(text), "S2-V02", "STAGE1_SCHEMA")

    # ------------------------------- строгая грамматика чисел
    def test_number_grammar_rejects_exponent(self):
        text = build_report(account_overrides={"Equity": "1e3",
                                               "Free Margin": "1000.00 USD"})
        self.assert_blocked(self.run_validator(text), "S2-F03", "Equity")

    def test_number_grammar_rejects_leading_dot(self):
        text = build_report(account_overrides={"Equity": ".5",
                                               "Free Margin": "1000.00 USD"})
        self.assert_blocked(self.run_validator(text), "S2-F03", "Equity")

    # ------------------------------- устойчивость разбора (B1, B2)
    def test_s2_f04_volume_garbage_blocks_instead_of_crashing(self):
        # раньше: ValueError и код 1; теперь блокировка по правилу
        text = build_report(symbol_overrides={
            "Volume Min / Step / Max": "1..2 / 0.01 / 50.00"})
        proc = self.run_validator(text)
        self.assert_blocked(proc, "S2-F04", "не разобраны")
        self.assertNotIn("Traceback", proc.stderr)

    def test_s2_f01_volume_absent_does_not_crash(self):
        # раньше: UnboundLocalError на vmin
        text = build_report(symbol_drop=("Volume Min / Step / Max",))
        proc = self.run_validator(text)
        self.assert_blocked(proc, "S2-F01", "Volume Min / Step / Max")
        self.assertNotIn("Traceback", proc.stderr)
        self.assertNotIn("UnboundLocalError", proc.stderr)

    # ------------------------------- отрицательная маржа (B3)
    def test_s2_m01_negative_margin_used_blocks(self):
        text = build_report(account_overrides={"Margin Used": "-100.00 USD",
                                               "Free Margin": "1100.00 USD"})
        self.assert_blocked(self.run_validator(text), "S2-M01", "не может быть отрицательной")

    def test_free_margin_may_be_negative(self):
        # Free Margin < 0 — законное состояние (Equity < Margin Used), не дефект
        text = build_report(account_overrides={"Margin Used": "1100.00 USD",
                                               "Free Margin": "-100.00 USD"})
        self.assert_passes(self.run_validator(text))

    # ------------------------------- строгие форматы (B4, B5)
    def test_s2_f06_margin_call_currency_needs_space(self):
        text = build_report(account_overrides={"Margin Call Level": "50.00USD"})
        proc = self.run_validator(text)
        self.assert_blocked(proc, "S2-F06", "не разобран")

    def test_s2_f04_bitmask_suffix_rejected(self):
        for label, value in (("Filling Modes Bitmask", "1abc"),
                             ("Order Modes Bitmask", "3x")):
            text = build_report(symbol_overrides={label: value})
            self.assert_blocked(self.run_validator(text), "S2-F04", label)

    def test_s2_f04_contract_size_suffix_rejected(self):
        text = build_report(symbol_overrides={"Contract Size": "100000.00abc"})
        self.assert_blocked(self.run_validator(text), "S2-F04", "Contract Size")

    # ------------------------------- счётчики и маркер (B6, B7)
    def test_s2_s01_counters_must_be_integer(self):
        text = build_report().replace("Collected fields: 113", "Collected fields: 113.7")
        self.assert_blocked(self.run_validator(text), "S2-S01", "не целое")

    def test_s2_s01_end_marker_exactly_once(self):
        twice = build_report() + "END OF REPORT\n"
        self.assert_blocked(self.run_validator(twice), "S2-S01", "ровно один")
        inline = build_report().replace("END OF REPORT", "note: END OF REPORT is here")
        self.assert_blocked(self.run_validator(inline), "S2-S01", "отсутствует")

    # ------------------------------- уникальность счётчиков (B10)
    def test_s2_s02_duplicate_collected_counter(self):
        text = build_report().replace("Collected fields: 113",
                                      "Collected fields: 113\nCollected fields: 0")
        self.assert_blocked(self.run_validator(text), "S2-S02", "Collected fields")

    def test_s2_s02_duplicate_missing_counter(self):
        text = build_report().replace("Missing fields: 0",
                                      "Missing fields: 0\nMissing fields: 5")
        self.assert_blocked(self.run_validator(text), "S2-S02", "Missing fields")

    def test_s2_s02_duplicate_file_write_errors_counter(self):
        text = build_report().replace("File write errors: 0",
                                      "File write errors: 0\nFile write errors: 9")
        self.assert_blocked(self.run_validator(text), "S2-S02", "File write errors")

    def test_s2_s01_counter_absent_blocks(self):
        text = build_report().replace("Collected fields: 113\n", "")
        self.assert_blocked(self.run_validator(text), "S2-S01", "отсутствует")

    # ------------------------------- аргумент --sl-points (B8)
    def test_sl_points_must_be_positive(self):
        for bad in ("0", "-5", "-200"):
            proc = self.run_validator(build_report(), "--sl-points", bad)
            self.assertEqual(proc.returncode, 1,
                             "--sl-points %s: ожидался код 1, получен %d"
                             % (bad, proc.returncode))
            self.assertIn("--sl-points", proc.stderr)
            self.assertNotIn("[BLOCKED]", proc.stdout)

    # ------------------------------- маржа мин. лота (S2-L01, A2)
    def test_s2_l01_margin_above_equity(self):
        text = build_report(account_overrides={"Equity": "1000.00"},
                            symbol_overrides={"Margin for MinLot (0.01)": "1500.00 USD"})
        self.assert_blocked(self.run_validator(text), "S2-L01", "больше Equity")

    # --------------------------------------------- разделение (S2-R01..R02)
    def test_s2_r01_no_stage2_permission_string(self):
        proc = self.run_validator(build_report(schema="2"))
        self.assertNotIn("Stage 2: РАЗРЕШЁН", proc.stdout)
        self.assertNotIn("РАЗРЕШЁН", proc.stdout)

    def test_s2_r02_admission_not_evaluated(self):
        proc = self.run_validator(build_report(schema="2"))
        # контракт задаёт выравнивание, поэтому проверяем состав, а не пробелы
        self.assertIn("ADMISSION:", proc.stdout)
        self.assertIn("NOT EVALUATED HERE", proc.stdout)

    # ---------------------------------------------- плечо (S2-L03, без порога)
    def test_s2_l03_leverage_500_not_blocked_by_constant(self):
        text = build_report(account_overrides={"Leverage": "1:500"})
        self.assert_passes(self.run_validator(text))


class MoneyParserTest(unittest.TestCase):
    """money() различает три состояния и не усекает числовую часть."""

    def setUp(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "validator_v126", REPO_ROOT / "tools" / "validate_stage1_v126.py")
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)

    def test_three_states_are_distinct(self):
        money = self.mod.money
        self.assertEqual(money("500 USD")[0], self.mod.MONEY_OK)
        self.assertEqual(money("500")[0], self.mod.MONEY_NO_CODE)
        self.assertEqual(money(".5")[0], self.mod.MONEY_BAD)
        self.assertEqual(money("5 usd")[0], self.mod.MONEY_BAD)
        self.assertEqual(money("5 USDX")[0], self.mod.MONEY_BAD)
        self.assertEqual(money("")[0], self.mod.MONEY_BAD)

    def test_numeric_part_is_not_truncated(self):
        money = self.mod.money
        self.assertEqual(money("500")[1], 500.0)
        self.assertEqual(money("1000")[1], 1000.0)
        self.assertEqual(money("0.5")[1], 0.5)
        self.assertEqual(money("500 USD")[1], 500.0)
        self.assertEqual(money("500 USD")[2], "USD")
        self.assertIsNone(money("500")[2], "без кода валюты валюта не выдумывается")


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
