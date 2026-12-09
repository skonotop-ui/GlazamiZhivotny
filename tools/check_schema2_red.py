#!/usr/bin/env python3
"""Проверка выполнения контракта SCHEMA 2 в CI.

Текущий режим — зелёный: SCHEMA 2 реализована в v1.26, и скрипт подтверждает,
что контракт выполнен, а не что тесты падают «как ожидалось». Красный прогон он
не подтверждает ни в каком режиме: при падении, ошибке или неожиданном успехе
job завершается с ненулевым кодом.

Проверяются одновременно пять условий:

    * выполнено ровно 78 тестов;
    * падений ноль (`FAIL:`);
    * ошибок выполнения ноль (`ERROR:`);
    * неожиданных успехов ноль;
    * код возврата unittest нулевой.

Смысл тот же: подтверждение должно быть машинным, а не словесным. Если контракт
снова начнёт расходиться с реализацией, job упадёт.

Использование:
    python3 tools/check_schema2_red.py
"""
import os
import re
import subprocess
import sys

MODULE = "tests.test_stage1_schema_v2"

EXPECTED_RAN = 78
EXPECTED_FAILURES = 0


def analyze(output: str, returncode: int):
    """Разбирает вывод unittest. Возвращает (ok, problems, counts)."""
    ran = re.search(r"^Ran (\d+) tests? in ", output, re.M)
    failures = len(re.findall(r"^FAIL: ", output, re.M))
    errors = len(re.findall(r"^ERROR: ", output, re.M))
    unexpected = len(re.findall(r"^UNEXPECTED SUCCESS: ", output, re.M))

    counts = {
        "ran": int(ran.group(1)) if ran else None,
        "failures": failures,
        "errors": errors,
        "unexpected": unexpected,
        "returncode": returncode,
    }

    problems = []
    if returncode != 0:
        problems.append("unittest завершился с кодом %d: контракт не выполняется"
                        % returncode)
    if ran is None:
        problems.append("в выводе нет строки 'Ran N tests' — прогон не состоялся")
    elif counts["ran"] != EXPECTED_RAN:
        problems.append("выполнено тестов %d, ожидалось %d — набор изменился"
                        % (counts["ran"], EXPECTED_RAN))
    if failures != EXPECTED_FAILURES:
        problems.append("падений %d, ожидалось %d"
                        % (failures, EXPECTED_FAILURES))
    if errors:
        problems.append("ошибок выполнения %d, ожидалось 0" % errors)
    if unexpected:
        problems.append("неожиданных успехов %d, ожидалось 0" % unexpected)
    return (not problems), problems, counts


def main() -> int:
    env = dict(os.environ)
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", MODULE],
        capture_output=True, text=True, env=env)
    out = proc.stdout + proc.stderr
    print(out)

    ok, problems, counts = analyze(out, proc.returncode)
    print("=== прогон контракта: тестов %s, падений %d, ошибок %d, "
          "неожиданных успехов %d, код %d ==="
          % (counts["ran"], counts["failures"], counts["errors"],
             counts["unexpected"], counts["returncode"]))
    print("=== ожидалось: тестов %d, падений %d, ошибок 0, "
          "неожиданных успехов 0, код 0 ==="
          % (EXPECTED_RAN, EXPECTED_FAILURES))

    if not ok:
        for p in problems:
            print("ОШИБКА: " + p, file=sys.stderr)
        return 1

    print("контракт SCHEMA 2 выполнен: %d тестов, падений %d"
          % (counts["ran"], counts["failures"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
