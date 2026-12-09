#!/usr/bin/env python3
"""Проверка «ожидаемого красного прогона» контракта SCHEMA 2.

Зачем: тесты `tests/test_stage1_schema_v2.py` помечены `expectedFailure`, потому
что SCHEMA 2 не реализована. Обычный прогон из-за этого зелёный, и по нему
нельзя убедиться, что тесты действительно падают. Этот скрипт запускает их в
строгом режиме и требует ровно ожидаемую картину:

    * выполнено ровно 28 тестов;
    * падений ровно 23 (`FAIL:`);
    * ошибок выполнения ноль (`ERROR:`);
    * неожиданных успехов ноль (`UNEXPECTED SUCCESS:`);
    * код возврата unittest ненулевой.

Проверять только количество `FAIL:` мало: 23 ожидаемых падения плюс ошибка
импорта или фикстуры дали бы ту же цифру, и ложный успех прошёл бы незамеченным.

Успех означает: контракт зафиксирован тестами и не выполнен — ровно то
состояние, в котором проект сейчас находится.

Использование:
    python3 tools/check_schema2_red.py
"""
import os
import re
import subprocess
import sys

MODULE = "tests.test_stage1_schema_v2"

EXPECTED_RAN = 28
EXPECTED_FAILURES = 23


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
    if returncode == 0:
        problems.append("unittest завершился с кодом 0: контракт, вероятно, "
                        "реализован — уберите expectedFailure")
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
    env = dict(os.environ, SCHEMA2_STRICT="1")
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", MODULE],
        capture_output=True, text=True, env=env)
    out = proc.stdout + proc.stderr
    print(out)

    ok, problems, counts = analyze(out, proc.returncode)
    print("=== строгий прогон: тестов %s, падений %d, ошибок %d, "
          "неожиданных успехов %d, код %d ==="
          % (counts["ran"], counts["failures"], counts["errors"],
             counts["unexpected"], counts["returncode"]))
    print("=== ожидалось: тестов %d, падений %d, ошибок 0, "
          "неожиданных успехов 0, код != 0 ==="
          % (EXPECTED_RAN, EXPECTED_FAILURES))

    if not ok:
        for p in problems:
            print("ОШИБКА: " + p, file=sys.stderr)
        return 1

    print("ожидаемый красный прогон подтверждён: %d падений из %d"
          % (counts["failures"], counts["ran"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
