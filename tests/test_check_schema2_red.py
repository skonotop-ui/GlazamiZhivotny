"""Тесты контроллера `tools/check_schema2_red.py`.

Скрипт решает, считать ли строгий прогон «ожидаемо красным». Ошибка в нём
означала бы ложное подтверждение, поэтому разбор вывода проверяется отдельно:
23 падения при одной ошибке выполнения не должны приниматься за успех.
"""
import importlib.util
import os
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "check_schema2_red", os.path.join(ROOT, "tools", "check_schema2_red.py"))
csr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(csr)


def make_output(ran=28, fails=23, errors=0, unexpected=0, tail="FAILED"):
    lines = ["", "====" * 10, ""]
    for i in range(fails):
        lines.append("FAIL: test_case_%02d (tests.test_stage1_schema_v2.X)" % i)
    for i in range(errors):
        lines.append("ERROR: test_error_%02d (tests.test_stage1_schema_v2.X)" % i)
    for i in range(unexpected):
        lines.append("UNEXPECTED SUCCESS: test_ok_%02d (tests.X)" % i)
    lines.append("")
    lines.append("----------------------------------------------------------------------")
    lines.append("Ran %d tests in 0.700s" % ran)
    lines.append("")
    lines.append(tail)
    return "\n".join(lines) + "\n"


class AnalyzeTest(unittest.TestCase):
    def test_expected_red_is_accepted(self):
        ok, problems, counts = csr.analyze(make_output(), 1)
        self.assertTrue(ok, problems)
        self.assertEqual(counts["ran"], 28)
        self.assertEqual(counts["failures"], 23)
        self.assertEqual(counts["errors"], 0)
        self.assertEqual(counts["unexpected"], 0)

    def test_zero_returncode_rejected(self):
        ok, problems, _ = csr.analyze(make_output(tail="OK (expected failures=23)"), 0)
        self.assertFalse(ok)
        self.assertTrue(any("кодом 0" in p for p in problems), problems)

    def test_extra_error_rejected(self):
        # 23 падения и одна ошибка выполнения — прежняя версия приняла бы это
        ok, problems, counts = csr.analyze(make_output(errors=1), 1)
        self.assertFalse(ok)
        self.assertEqual(counts["errors"], 1)
        self.assertTrue(any("ошибок выполнения" in p for p in problems), problems)

    def test_unexpected_success_rejected(self):
        ok, problems, _ = csr.analyze(make_output(unexpected=1), 1)
        self.assertFalse(ok)
        self.assertTrue(any("неожиданных успехов" in p for p in problems), problems)

    def test_wrong_test_count_rejected(self):
        ok, problems, counts = csr.analyze(make_output(ran=27), 1)
        self.assertFalse(ok)
        self.assertEqual(counts["ran"], 27)
        self.assertTrue(any("выполнено тестов 27" in p for p in problems), problems)

    def test_wrong_failure_count_rejected(self):
        ok, problems, _ = csr.analyze(make_output(fails=22), 1)
        self.assertFalse(ok)
        self.assertTrue(any("падений 22" in p for p in problems), problems)

    def test_missing_ran_line_rejected(self):
        # прогон не состоялся: нет ни строки Ran, ни падений
        ok, problems, counts = csr.analyze("Traceback: boom\n", 1)
        self.assertFalse(ok)
        self.assertIsNone(counts["ran"])
        self.assertTrue(any("Ran N tests" in p for p in problems), problems)

    def test_expectations_match_real_suite(self):
        # числа в скрипте соответствуют фактическому набору
        self.assertEqual(csr.EXPECTED_RAN, 28)
        self.assertEqual(csr.EXPECTED_FAILURES, 23)


if __name__ == "__main__":
    unittest.main()
