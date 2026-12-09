#!/usr/bin/env python3
"""Сверка пересчитанных артефактов с ЭТАЛОННЫМ манифестом (DEF-CI-01/03).

Зачем это нужно. `verify_v31.py` проверяет, что файлы в `results_v31/`
совпадают с `MANIFEST.md`, лежащим в той же папке. Но модель v3.1.3 при
запуске перезаписывает и файлы, и сам манифест. Значит такая проверка
доказывает только внутреннюю согласованность свежего прогона, а не
совпадение с опубликованными ранее артефактами.

Этот скрипт берёт манифест, зафиксированный в Git ДО запуска модели,
и сравнивает с ним то, что получилось после пересчёта.

Fail-closed (DEF-CI-03): эталон обязан содержать РОВНО четыре ожидаемых
файла. Пропавшая строка, лишняя строка, дубликат, битый sha256 или
нечисловой размер — ошибка, а не «сравнили что осталось».

Использование:
    python3 audit/compare_manifest.py ЭТАЛОННЫЙ_MANIFEST.md audit/results_v31

Эталон в CI снимается так:
    git show HEAD:audit/results_v31/MANIFEST.md > /tmp/reference_MANIFEST.md
"""
import hashlib
import os
import re
import sys

PREFIX = "| `results_v31/"

# Жёсткий список: без него манифест, потерявший строку, «проходил» бы.
EXPECTED = frozenset({"paths.csv.gz", "mirror.csv", "summary.json",
                      "loss_bound.csv"})

SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def parse_manifest(path):
    """Разбирает markdown-таблицу манифеста. Возвращает (rows, errors).

    Строгий разбор: любая табличная строка обязана иметь ровно три колонки, а
    её первая колонка — путь вида `results_v31/<имя>`. Строки, не похожие на
    запись (заголовок, разделитель), пропускаются; всё остальное, включая
    абсолютные пути вида `/results_v31/...` и вложенные `a/b`, — ошибка.
    Молчаливого пропуска нет: раньше строка с чужим префиксом просто
    игнорировалась, и файл «исчезал» из сверки без диагностики.
    """
    rows, errors = {}, []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells[0] == "файл":                       # заголовок таблицы
                continue
            if all(set(c) <= set("-: ") for c in cells):  # |---|---|
                continue
            if len(cells) != 3:
                errors.append(
                    f"строка {lineno}: колонок {len(cells)}, ожидалось 3")
                continue
            full = cells[0].strip("`").strip()
            if not full.startswith("results_v31/"):
                errors.append(f"строка {lineno}: неверный путь {full!r}")
                continue
            try:
                size = int(cells[1])
            except ValueError:
                errors.append(f"строка {lineno}: размер не число: {cells[1]!r}")
                continue
            digest = cells[2].strip("`")
            if not SHA_RE.match(digest):
                errors.append(f"строка {lineno}: sha256 не 64 hex-символа")
                continue
            name = full[len("results_v31/"):]
            if name in rows:
                errors.append(f"строка {lineno}: дубликат файла {name}")
                continue
            rows[name] = (size, digest)
    return rows, errors


def main(argv=None):
    argv = sys.argv if argv is None else argv
    if len(argv) != 3:
        print("использование: compare_manifest.py ЭТАЛОН.md КАТАЛОГ_РЕЗУЛЬТАТОВ")
        return 2
    ref_path, res_dir = argv[1], argv[2]

    if not os.path.isfile(ref_path):
        print(f"FAIL: эталонный манифест не найден: {ref_path}")
        return 1

    ref, errors = parse_manifest(ref_path)

    print(f"=== Сверка с эталоном: {ref_path} ===")
    print(f"файлов в эталоне: {len(ref)} из {len(EXPECTED)} ожидаемых")

    failures = 0
    for err in errors:
        print(f"FAIL: манифест повреждён — {err}")
        failures += 1

    missing_ref = EXPECTED - set(ref)
    extra_ref = set(ref) - EXPECTED
    if missing_ref:
        print(f"FAIL: в эталоне нет файлов: {sorted(missing_ref)}")
        failures += 1
    if extra_ref:
        print(f"FAIL: в эталоне лишние файлы: {sorted(extra_ref)}")
        failures += 1

    for name in sorted(EXPECTED & set(ref)):
        want_size, want_sha = ref[name]
        path = os.path.join(res_dir, name)
        if not os.path.isfile(path):
            print(f"FAIL: {name} отсутствует в результатах")
            failures += 1
            continue
        got_size, got_sha = os.path.getsize(path), sha256(path)
        if got_sha != want_sha:
            print(f"FAIL: {name}: sha256 {got_sha[:16]}… != {want_sha[:16]}…")
            failures += 1
        elif got_size != want_size:
            print(f"FAIL: {name}: размер {got_size} != {want_size}")
            failures += 1
        else:
            print(f"OK:   {name}: {got_sha[:16]}… ({got_size} байт)")

    if failures:
        print(f"\nИТОГ: {failures} проблем — воспроизводимость НЕ подтверждена")
        return 1

    print(f"\nИТОГ: все {len(EXPECTED)} файла побайтово совпали с эталоном из Git")
    return 0


if __name__ == "__main__":
    sys.exit(main())
