#!/usr/bin/env python3
"""Сверка пересчитанных артефактов с ЭТАЛОННЫМ манифестом (DEF-CI-01).

Зачем это нужно. `verify_v31.py` проверяет, что файлы в `results_v31/`
совпадают с `MANIFEST.md`, лежащим в той же папке. Но модель v3.1.3 при
запуске перезаписывает и файлы, и сам манифест. Значит такая проверка
доказывает только внутреннюю согласованность свежего прогона, а не
совпадение с опубликованными ранее артефактами.

Этот скрипт закрывает пробел: он берёт манифест, зафиксированный в Git
ДО запуска модели, и сравнивает с ним то, что получилось после пересчёта.
Любое расхождение — ненулевой код возврата.

Использование:
    python3 audit/compare_manifest.py ЭТАЛОННЫЙ_MANIFEST.md audit/results_v31

Эталон в CI снимается так:
    git show HEAD:audit/results_v31/MANIFEST.md > /tmp/reference_MANIFEST.md
"""
import hashlib
import os
import sys

PREFIX = "| `results_v31/"


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def parse_manifest(path):
    """Возвращает {имя файла: (размер, sha256)} из markdown-таблицы."""
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith(PREFIX):
                continue
            parts = [p.strip() for p in line.split("|")]
            name = parts[1].strip("`").split("/")[1]
            size = int(parts[2])
            digest = parts[3].strip("`")
            rows[name] = (size, digest)
    return rows


def main():
    if len(sys.argv) != 3:
        sys.exit("использование: compare_manifest.py ЭТАЛОН.md КАТАЛОГ_РЕЗУЛЬТАТОВ")
    ref_path, res_dir = sys.argv[1], sys.argv[2]

    if not os.path.isfile(ref_path):
        sys.exit(f"FAIL: эталонный манифест не найден: {ref_path}")

    ref = parse_manifest(ref_path)
    if not ref:
        sys.exit(f"FAIL: в эталоне нет строк результатов: {ref_path}")

    print(f"=== Сверка с эталоном: {ref_path} ===")
    print(f"файлов в эталоне: {len(ref)}")

    failures = 0
    for name, (want_size, want_sha) in sorted(ref.items()):
        path = os.path.join(res_dir, name)
        if not os.path.isfile(path):
            print(f"FAIL: {name} отсутствует")
            failures += 1
            continue
        got_size = os.path.getsize(path)
        got_sha = sha256(path)
        if got_sha != want_sha:
            print(f"FAIL: {name}: sha256 {got_sha[:16]}… != {want_sha[:16]}…")
            failures += 1
        elif got_size != want_size:
            print(f"FAIL: {name}: размер {got_size} != {want_size}")
            failures += 1
        else:
            print(f"OK:   {name}: {got_sha[:16]}… ({got_size} байт)")

    # манифест не должен потерять файлы: сверяем состав каталога
    have = {f for f in os.listdir(res_dir)
            if os.path.isfile(os.path.join(res_dir, f)) and f != "MANIFEST.md"}
    extra = have - set(ref)
    if extra:
        # Прочие файлы (factorial.json, version_diff*.json) создаются другими
        # скриптами и в этот манифест не входят — это не расхождение.
        print(f"примечание: вне манифеста лежат {sorted(extra)}")

    if failures:
        print(f"\nИТОГ: {failures} расхождений с эталоном — воспроизводимость НЕ подтверждена")
        sys.exit(1)

    print(f"\nИТОГ: все {len(ref)} файлов побайтово совпали с эталоном из Git")


if __name__ == "__main__":
    main()
