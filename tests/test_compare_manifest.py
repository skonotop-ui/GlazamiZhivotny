"""Тесты fail-closed сверки с эталонным манифестом (DEF-CI-03).

Проверяем, что повреждённый или неполный эталон НЕ даёт успешного кода:
пропавшая строка, лишняя строка, дубликат, битый sha256, нечисловой размер,
разошедшееся содержимое артефакта.
"""
import hashlib
import importlib.util
import os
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
        digest = digest or hashlib.sha256(open(full, "rb").read()).hexdigest()
        size = os.path.getsize(full) if size is None else size
        path = path or f"results_v31/{name}"
        return f"| `{path}` | {size} | `{digest}` |{extra}\n"

    def write_ref(self, lines=None):
        body = "| файл | байт | sha256 |\n|---|---|---|\n"
        body += "".join(lines if lines is not None else [self.line(n) for n in NAMES])
        with open(self.ref, "w", encoding="utf-8") as fh:
            fh.write(body)

    def run_cmp(self):
        return cm.main(["compare_manifest.py", self.ref, self.res])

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
