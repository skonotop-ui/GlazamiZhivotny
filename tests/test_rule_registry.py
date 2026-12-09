"""Структурная трассировка: правило ↔ код ↔ тест ↔ документ.

Страж отвечает на один вопрос: не потерялось ли правило по дороге. Он не
проверяет, что тест утверждает именно то, что нужно — это делает содержательный
аудит человеком. Здесь ловится другое: правило в коде без записи в реестре,
запись в реестре без правила в коде и правило без названного теста.
"""
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOC = REPO_ROOT / "docs" / "STAGE1_SCHEMA_V126.md"
VALIDATOR = REPO_ROOT / "tools" / "validate_stage1_v126.py"
TESTS_DIR = REPO_ROOT / "tests"

EXTERNAL_MARKS = ("инвариант", "внешнее")


def _cells(line):
    """Ячейки строки markdown-таблицы без потери крайних разделителей."""
    return [c.strip() for c in line.strip()[1:-1].split("|")]


def registry_rows():
    text = DOC.read_text(encoding="utf-8")
    if "## 12. Реестр правил" not in text:
        return []
    body = text.split("## 12. Реестр правил", 1)[1]
    rows = []
    for line in body.splitlines():
        if not line.startswith("| S2-"):
            continue
        cells = _cells(line)
        if len(cells) != 5:
            rows.append({"broken": line})
            continue
        rows.append({"id": cells[0], "condition": cells[1], "result": cells[2],
                     "place": cells[3], "tests": cells[4]})
    return rows


def emitted_rules():
    code = VALIDATOR.read_text(encoding="utf-8")
    return sorted(set(re.findall(r"\[(S2-[A-Z]\d{2})\]", code)))


def existing_tests():
    names = set()
    for path in TESTS_DIR.glob("test_*.py"):
        names.update(re.findall(r"def (test_\w+)\(", path.read_text(encoding="utf-8")))
    return names


class RuleRegistryTest(unittest.TestCase):

    def test_registry_is_complete_and_well_formed(self):
        rows = registry_rows()
        self.assertGreaterEqual(len(rows), 20, "реестр пуст или обрезан")
        for row in rows:
            self.assertNotIn("broken", row, "в реестре строка не из пяти ячеек")
            for field in ("id", "condition", "result", "place", "tests"):
                self.assertTrue(row[field], "пустая ячейка %s в %s" % (field, row["id"]))

    def test_every_rule_in_code_is_registered(self):
        registered = {r["id"] for r in registry_rows()}
        missing = [rule for rule in emitted_rules() if rule not in registered]
        self.assertEqual(missing, [], "правила в коде без записи в реестре: %s" % missing)

    def test_every_registered_rule_exists_in_code(self):
        code = VALIDATOR.read_text(encoding="utf-8")
        absent = []
        for row in registry_rows():
            if any(mark in row["place"] for mark in EXTERNAL_MARKS):
                continue
            if row["id"] not in code:
                absent.append(row["id"])
        self.assertEqual(absent, [], "реестр обещает правила, которых нет в коде: %s" % absent)

    def test_every_rule_names_existing_tests(self):
        known = existing_tests()
        broken = []
        for row in registry_rows():
            names = [n.strip() for n in row["tests"].split(",") if n.strip() and n.strip() != "—"]
            if not names:
                broken.append("%s: тест не назван" % row["id"])
            for name in names:
                if name not in known:
                    broken.append("%s: тест %s не найден" % (row["id"], name))
        self.assertEqual(broken, [], "\n".join(broken))

    def test_external_requirements_are_not_promised_by_validator(self):
        text = DOC.read_text(encoding="utf-8")
        self.assertIn("## 11. Внешние требования", text)
        self.assertIn("S2-C02", text.split("## 11. Внешние требования", 1)[1])
        self.assertNotIn("S2-C02", VALIDATOR.read_text(encoding="utf-8"),
                         "внешнее требование не должно выдаваться за правило валидатора")

    def test_registry_covers_every_emitted_rule_with_a_test(self):
        # у каждого правила кода назван хотя бы один тест
        rows = {r["id"]: r for r in registry_rows()}
        without = [rule for rule in emitted_rules()
                   if not rows.get(rule, {}).get("tests", "").strip()
                   or rows[rule]["tests"].strip() == "—"]
        self.assertEqual(without, [], "правила без теста: %s" % without)


if __name__ == "__main__":
    unittest.main()
