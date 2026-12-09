"""Тесты fail-closed сверки с эталонным манифестом (DEF-CI-03).

Проверяем, что повреждённый или неполный эталон НЕ даёт успешного кода:
пропавшая строка, лишняя строка, дубликат, битый sha256, нечисловой размер,
разошедшееся содержимое артефакта.
"""
import contextlib
import hashlib
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "compare_manifest", os.path.join(ROOT, "audit", "compare_manifest.py"))
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)

NAMES = sorted(cm.EXPECTED)


class ManifestComparisonTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.res = os.path.join(self.dir, "results_v31")
        os.makedirs(self.res)
        # четыре файла с известным содержимым
        for i, name in enumerate(NAMES):
            with open(os.path.join(self.res, name), "wb") as fh:
                fh.write(f"content-{i}\n".encode())
        self.ref = os.path.join(self.dir, "MANIFEST.md")
        self.write_ref()

    def tearDown(self):
        self.tmp.cleanup()

    def line(self, name, path=None, extra="", size=None, digest=None):
        full = os.path.join(self.res, name)
        if digest is None:
            with open(full, "rb") as fh:
                digest = hashlib.sha256(fh.read()).hexdigest()
        size = os.path.getsize(full) if size is None else size
        path = f"results_v31/{name}" if path is None else path
        return f"| `{path}` | {size} | `{digest}` |{extra}\n"

    def write_ref(self, lines=None):
        body = "| файл | байт | sha256 |\n|---|---|---|\n"
        body += "".join(lines if lines is not None else [self.line(n) for n in NAMES])
        with open(self.ref, "w", encoding="utf-8") as fh:
            fh.write(body)

    def run_cmp(self):
        return cm.main(["compare_manifest.py", self.ref, self.res])

    def run_cmp_capture(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cm.main(["compare_manifest.py", self.ref, self.res])
        return rc, buf.getvalue()

    def assert_fails(self, needle=None):
        """Отказ обязателен: код 1 И отсутствие ложного PASS в выводе."""
        rc, out = self.run_cmp_capture()
        self.assertEqual(rc, 1, out)
        self.assertNotIn("ИТОГ: все", out)
        self.assertIn("НЕ подтверждена", out)
        if needle:
            self.assertIn(needle, out)
        return out

    # ---------------------------------------------------------------- PASS
    def test_all_four_match(self):
        self.assertEqual(self.run_cmp(), 0)

    def test_duplicate_lines_rejected(self):
        self.write_ref([self.line(n) for n in NAMES] + [self.line(NAMES[0])])
        self.assertEqual(self.run_cmp(), 1)

    def test_missing_entry_rejected(self):
        self.write_ref([self.line(n) for n in NAMES[:-1]])
        self.assertEqual(self.run_cmp(), 1)

    def test_extra_entry_rejected(self):
        extra = os.path.join(self.res, "factorial.json")
        with open(extra, "wb") as fh:
            fh.write(b"x")
        line = (f"| `results_v31/factorial.json` | 1 | `"
                f"{hashlib.sha256(b'x').hexdigest()}` |\n")
        self.write_ref([self.line(n) for n in NAMES] + [line])
        self.assertEqual(self.run_cmp(), 1)

    def test_broken_sha_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = body[0].replace("`", "`", 1)
        # портим sha в первой строке
        parts = body[0].split("|")
        parts[3] = " `zzzz` "
        body[0] = "|".join(parts)
        self.write_ref(body)
        self.assertEqual(self.run_cmp(), 1)

    def test_non_numeric_size_rejected(self):
        body = [self.line(n) for n in NAMES]
        parts = body[0].split("|")
        parts[2] = " много "
        body[0] = "|".join(parts)
        self.write_ref(body)
        self.assertEqual(self.run_cmp(), 1)

    def test_extra_column_rejected(self):
        # лишняя колонка = испорченная строка; раньше условие было len < 5
        body = [self.line(n) for n in NAMES]
        body[0] = self.line(NAMES[0], extra=" лишнее |")
        self.write_ref(body)
        self.assertEqual(self.run_cmp(), 1)

    def test_wrong_prefix_path_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = self.line(NAMES[0], path=f"results/{NAMES[0]}")
        self.write_ref(body)
        self.assertEqual(self.run_cmp(), 1)

    def test_nested_path_rejected(self):
        # basename совпадает, путь — нет: раньше это прошло бы
        body = [self.line(n) for n in NAMES]
        body[0] = self.line(NAMES[0], path=f"results_v31/sub/{NAMES[0]}")
        self.write_ref(body)
        self.assertEqual(self.run_cmp(), 1)

    # ------------------------------------------- экзотические пути (аудит)
    def test_empty_path_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = self.line(NAMES[0], path="")
        self.write_ref(body)
        self.assert_fails("неверный путь")

    def test_absolute_path_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = self.line(NAMES[0], path=f"/results_v31/{NAMES[0]}")
        self.write_ref(body)
        self.assert_fails("неверный путь")

    def test_parent_dir_path_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = self.line(NAMES[0], path=f"results_v31/../results_v31/{NAMES[0]}")
        self.write_ref(body)
        self.assert_fails("недопустимое имя")

    def test_double_separator_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = self.line(NAMES[0], path=f"results_v31//{NAMES[0]}")
        self.write_ref(body)
        self.assert_fails("недопустимое имя")

    def test_inner_space_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = self.line(NAMES[0], path=f"results_v31/ {NAMES[0]}")
        self.write_ref(body)
        self.assert_fails("недопустимое имя")

    def test_order_does_not_matter(self):
        # порядок строк не должен влиять на результат
        lines = [self.line(n) for n in NAMES]
        self.write_ref(list(reversed(lines)))
        self.assertEqual(self.run_cmp(), 0)

    def test_duplicate_message_mentions_line(self):
        self.write_ref([self.line(n) for n in NAMES] + [self.line(NAMES[0])])
        self.assert_fails("дубликат")

    def test_column_count_message_is_exact(self):
        body = [self.line(n) for n in NAMES]
        parts = body[0].split("|")
        body[0] = "|".join(parts + [" лишнее "])
        self.write_ref(body)
        self.assert_fails("колонок")

    def test_sha_message_names_the_file(self):
        body = [self.line(n) for n in NAMES]
        bad = hashlib.sha256(b"other").hexdigest()
        body[0] = self.line(NAMES[0], digest=bad)
        self.write_ref(body)
        out = self.assert_fails("sha256")
        self.assertIn(NAMES[0], out)


    # ------------------------------- точность формата служебных строк (аудит)
    def test_malformed_header_is_error(self):
        body = "| файл | байт |\n|---|---|---|\n"
        body += "".join(self.line(n) for n in NAMES)
        with open(self.ref, "w", encoding="utf-8") as fh:
            fh.write(body)
        self.assert_fails("колонок 2")

    def test_blank_table_row_is_error(self):
        self.write_ref([self.line(n) for n in NAMES] + ["|  |  |  |\n"])
        self.assert_fails("неверный путь")

    def test_separator_lookalike_with_data_is_error(self):
        self.write_ref([self.line(n) for n in NAMES] + [f"| --- | 10 | `{'a'*64}` |\n"])
        self.assert_fails("неверный путь")

    def test_unclosed_table_row_is_error(self):
        # последняя строка таблицы без закрывающего "|"
        body = [self.line(n) for n in NAMES]
        body[-1] = body[-1].rstrip("\n")[:-1]
        self.write_ref(body)
        self.assert_fails("без закрывающего |")

    # ---------------------------------- путь не нормализуется в разрешённый
    def test_duplicated_prefix_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = self.line(NAMES[0], path=f"results_v31/results_v31/{NAMES[0]}")
        self.write_ref(body)
        self.assert_fails("недопустимое имя")

    def test_trailing_slash_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = self.line(NAMES[0], path=f"results_v31/{NAMES[0]}/")
        self.write_ref(body)
        self.assert_fails("недопустимое имя")

    def test_dot_slash_prefix_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = self.line(NAMES[0], path=f"./results_v31/{NAMES[0]}")
        self.write_ref(body)
        self.assert_fails("неверный путь")

    def test_backslash_path_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = self.line(NAMES[0], path="results_v31\\" + NAMES[0])
        self.write_ref(body)
        self.assert_fails("неверный путь")


    # ------------------- граничные разделители и строки вне формата (DEF-CI-04)
    def test_double_leading_pipe_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = "|" + body[0].strip("\n") + "\n"
        self.write_ref(body)
        self.assert_fails("лишние граничные разделители")

    def test_double_trailing_pipe_rejected(self):
        body = [self.line(n) for n in NAMES]
        body[0] = body[0].rstrip("\n") + "|\n"
        self.write_ref(body)
        self.assert_fails("лишние граничные разделители")

    def test_double_bordered_header_rejected(self):
        body = "|| файл | байт | sha256 ||\n|---|---|---|\n"
        body += "".join(self.line(n) for n in NAMES)
        with open(self.ref, "w", encoding="utf-8") as fh:
            fh.write(body)
        self.assert_fails("лишние граничные разделители")

    def test_double_bordered_separator_rejected(self):
        body = "| файл | байт | sha256 |\n||---|---|---||\n"
        body += "".join(self.line(n) for n in NAMES)
        with open(self.ref, "w", encoding="utf-8") as fh:
            fh.write(body)
        self.assert_fails("лишние граничные разделители")

    def test_data_row_without_leading_pipe_rejected(self):
        # внутри таблицы строка без начального "|" — не молчаливый пропуск
        body = [self.line(n) for n in NAMES]
        row = body[0].strip("\n")[1:]
        body.insert(1, " " + NAMES[0] + " | 10 | `" + "a" * 64 + "` |\n")
        self.write_ref(body)
        self.assert_fails("без начального |")

    def test_pipe_less_valid_looking_row_rejected(self):
        body = [self.line(n) for n in NAMES]
        row = body[0].strip("\n")[1:-1].lstrip()
        body.insert(1, row + "\n")
        self.write_ref(body)
        self.assert_fails("без начального |")

    def test_single_boundary_row_accepted(self):
        # нормальная строка с одной парой внешних "|" проходит
        self.write_ref([self.line(n) for n in NAMES])
        self.assertEqual(self.run_cmp(), 0)

    def test_content_drift_rejected(self):
        with open(os.path.join(self.res, "summary.json"), "wb") as fh:
            fh.write(b"changed")
        self.assertEqual(self.run_cmp(), 1)

    def test_missing_artifact_rejected(self):
        os.remove(os.path.join(self.res, "mirror.csv"))
        self.assertEqual(self.run_cmp(), 1)

    def test_bad_usage_returns_2(self):
        self.assertEqual(cm.main(["compare_manifest.py", self.ref]), 2)


if __name__ == "__main__":
    unittest.main()


class RealProcessExitCodeTest(unittest.TestCase):
    """Проверка фактического кода возврата процесса, а не возврата функции."""

    SCRIPT = os.path.join(ROOT, "audit", "compare_manifest.py")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        self.res = os.path.join(d, "results_v31")
        os.makedirs(self.res)
        rows = []
        for i, name in enumerate(NAMES):
            data = f"content-{i}\n".encode()
            with open(os.path.join(self.res, name), "wb") as fh:
                fh.write(data)
            rows.append("| `results_v31/%s` | %d | `%s` |" % (
                name, len(data), hashlib.sha256(data).hexdigest()))
        self.ref = os.path.join(d, "MANIFEST.md")
        with open(self.ref, "w", encoding="utf-8") as fh:
            fh.write("| файл | байт | sha256 |\n|---|---|---|\n"
                     + "\n".join(rows) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def run_proc(self, *args):
        return subprocess.run([sys.executable, self.SCRIPT, *args],
                              capture_output=True, text=True)

    def test_process_returns_0_on_match(self):
        r = self.run_proc(self.ref, self.res)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("ИТОГ: все 4", r.stdout)

    def test_process_returns_1_on_broken_manifest(self):
        with open(self.ref, "a", encoding="utf-8") as fh:
            fh.write("| `results_v31/sub/%s` | 1 | `%s` |\n" % (NAMES[0], "a"*64))
        r = self.run_proc(self.ref, self.res)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertNotIn("ИТОГ: все", r.stdout)

    def test_process_returns_1_on_drift(self):
        with open(os.path.join(self.res, NAMES[0]), "ab") as fh:
            fh.write(b"x")
        r = self.run_proc(self.ref, self.res)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    def test_process_returns_1_on_missing_reference(self):
        r = self.run_proc(os.path.join(self.tmp.name, "nope.md"), self.res)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    def test_process_returns_2_on_bad_usage(self):
        r = self.run_proc(self.ref)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
