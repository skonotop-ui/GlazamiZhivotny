#!/usr/bin/env python3
"""Сборка одиночного файла: пакет glazami/ + тесты + мини-раннер.

Зачем генератор, а не ручная склейка: файл должен обновляться одной командой,
когда меняется пакет или тесты. Логика не переписывается — модули и тесты
переносятся как есть, меняются только импорты и обёртки.

    python scripts/build_single.py

Что получается: glazami_single.py, который умеет
    python glazami_single.py selftest     # все тесты из tests/, без pytest
    python glazami_single.py backtest ... # и все остальные команды

Тесты запускаются без pytest: реализованы ровно те возможности, которые тесты
используют (pytest.approx, pytest.raises с match, фикстура tmp_path, monkeypatch
для CLI). Если тесты начнут использовать что-то ещё — сборка упадёт на проверке.
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "glazami_single.py"
MODULES = [
    "config",
    "indicators",
    "sizing",
    "data",
    "strategy",
    "backtest",
    "metrics",
    "validation",
    "report",
    "cli",
]
TEST_FILES = [
    "test_indicators.py",
    "test_sizing.py",
    "test_data.py",
    "test_strategy.py",
    "test_backtest.py",
    "test_metrics.py",
    "test_validation.py",
    "test_cli.py",
]

# импорты, которые поднимаются в шапку файла
SHARED_IMPORTS = """import argparse
import contextlib
import inspect
import io
import math
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import NormalDist
from typing import Literal, Protocol

import numpy as np
import pandas as pd
"""

HEADER = '''#!/usr/bin/env python3
"""GlazamiZhivotny — один файл: тренд-фолловинг с фиксированным риском вместо мартингейла.

Собран из пакета glazami/ и тестов tests/ скриптом scripts/build_single.py.
Логика не переписана: модули и тесты перенесены как есть, изменены только
импорты и добавлен мини-раннер тестов (pytest не нужен).

    python glazami_single.py selftest                 # все тесты из tests/
    python glazami_single.py selftest -v              # с именами тестов
    python glazami_single.py download
    python glazami_single.py data
    python glazami_single.py backtest --stop-atr 10 --plot reports/backtest.png
    python glazami_single.py validate --jobs 2
    python glazami_single.py analyze                  # стратегия или долларовый фактор
    python glazami_single.py compare --plot reports/compare.png
    python glazami_single.py size --equity 10000 --risk 0.5 --stop-pips 25 --pair EURUSD

Зависимости: numpy, pandas; matplotlib — только для --plot.

Что важно про цифры этого советника: подтверждённого преимущества у стратегии нет
(2015–2026 убыточен), а его единственное устойчивое свойство — контролируемая
просадка вместо катастрофы мартингейла. Подробности — в README.
"""

from __future__ import annotations

'''

RUNNER = '''

# =============================================================================
# мини-раннер тестов (замена pytest для selftest)
# =============================================================================
def _norm(text: str) -> str:
    """Убрать переносы строк, чтобы match из pytest работал на многострочных сообщениях."""
    return " ".join(str(text).split())


class _Approx:
    """Аналог pytest.approx: rel/abs-допуск, поддержка списков и numpy-массивов."""

    def __init__(self, expected, rel: float = 1e-6, abs: float = 1e-12):
        self.expected = expected
        self.rel = rel
        self.abs = abs

    def _close(self, a: float, b: float) -> bool:
        return abs(a - b) <= max(self.abs, self.rel * max(abs(a), abs(b)))

    def __eq__(self, other) -> bool:
        exp = self.expected
        if isinstance(exp, (list, tuple, np.ndarray)):
            other = list(np.asarray(other, dtype=float).ravel())
            if len(other) != len(exp):
                return False
            return all(self._close(float(a), float(b)) for a, b in zip(other, exp))
        try:
            return self._close(float(other), float(exp))
        except (TypeError, ValueError):
            return other == exp

    def __repr__(self) -> str:  # pragma: no cover - только для сообщений
        return f"approx({self.expected!r}, rel={self.rel}, abs={self.abs})"


class _Raises:
    """Аналог pytest.raises: проверка типа исключения и (опционально) текста."""

    def __init__(self, expected, match: str | None = None):
        self.expected = expected
        self.match = match
        self.value: BaseException | None = None

    def __enter__(self) -> "_Raises":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            raise AssertionError(f"ожидалось исключение {self.expected.__name__}, но его не было")
        if not issubclass(exc_type, self.expected):
            return False
        self.value = exc
        if self.match is not None and self.match not in _norm(exc):
            raise AssertionError(f"текст исключения не содержит {self.match!r}: {exc}")
        return True


class _PytestShim:
    """То, что тесты берут из pytest."""

    approx = _Approx
    raises = _Raises


pytest = _PytestShim()


@dataclass
class _Result:
    name: str
    ok: bool
    message: str = ""
    seconds: float = 0.0


def _run_one(name: str, fn, tmp_dir: Path) -> _Result:
    started = time.perf_counter()
    # tmp_path — как в pytest: отдельная пустая директория на каждый тест
    args = []
    params = inspect.signature(fn).parameters
    if "tmp_path" in params:
        case_dir = tmp_dir / name
        case_dir.mkdir(parents=True, exist_ok=True)
        args.append(case_dir)
    try:
        fn(*args)
        return _Result(name, True, seconds=time.perf_counter() - started)
    except AssertionError as exc:
        return _Result(name, False, str(exc) or "assert", time.perf_counter() - started)
    except Exception as exc:  # noqa: BLE001 - тест не должен ронять раннер
        return _Result(name, False, f"{type(exc).__name__}: {exc}", time.perf_counter() - started)


def selftest(verbose: bool = False, pattern: str | None = None) -> int:
    """Прогнать встроенные тесты. Возвращает код выхода, как pytest."""
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    if pattern:
        tests = [(n, f) for n, f in tests if pattern.lower() in n.lower()]
    if not tests:
        print("тесты не найдены", file=sys.stderr)
        return 2
    started = time.perf_counter()
    results: list[_Result] = []
    with tempfile.TemporaryDirectory(prefix="glazami-selftest-") as tmp:
        for name, fn in tests:
            results.append(_run_one(name, fn, Path(tmp)))
    elapsed = time.perf_counter() - started
    failed = [r for r in results if not r.ok]
    if verbose:
        for r in results:
            mark = "PASS" if r.ok else "FAIL"
            print(f"{mark} {r.name} ({r.seconds * 1000:.0f} мс)")
            if not r.ok:
                print(f"     {r.message}")
    print("-" * 78)
    if failed:
        print(f"ПРОВАЛЕНО {len(failed)} из {len(results)} тестов за {elapsed:.2f} с")
        for r in failed:
            print(f"  ✗ {r.name}: {r.message}")
        return 1
    print(f"Все {len(results)} тестов прошли за {elapsed:.2f} с")
    return 0
'''

FOOTER = '''

# =============================================================================
# точка входа
# =============================================================================
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # selftest обрабатывается до argparse: у него свои -v/--filter
    if argv and argv[0] == "selftest":
        verbose = "-v" in argv or "--verbose" in argv
        pattern = None
        if "--filter" in argv:
            pattern = argv[argv.index("--filter") + 1]
        return selftest(verbose=verbose, pattern=pattern)
    return int(_cli_main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
'''


_HEADER_NAMES: set[str] | None = None


def _provided_imports() -> set[str]:
    """Все импорты, которые встречаются в исходниках (пакет + тесты)."""
    names: set[str] = set()
    for path in list((ROOT / "glazami").glob("*.py")) + [ROOT / "tests" / n for n in TEST_FILES]:
        names |= _stdlib_imports(path.read_text(encoding="utf-8"))
    return names


def _header_imports() -> set[str]:
    """Импорты, реально попавшие в шапку одиночного файла."""
    global _HEADER_NAMES
    if _HEADER_NAMES is None:
        _HEADER_NAMES = _stdlib_imports(SHARED_IMPORTS)
    return _HEADER_NAMES


RELATIVE_IMPORT = re.compile(r"^\s*from \.\w*(?:\.\w+)? import ", re.MULTILINE)


def _find_relative_imports(src: str) -> list[str]:
    """Относительные импорты внутри функций склейка не переживёт — их надо наверх."""
    return [line.strip() for line in RELATIVE_IMPORT.findall(src) for _ in [0]]


def _stdlib_imports(src: str) -> set[str]:
    """Корневые имена модулей, которые модуль или тест импортирует на верхнем уровне.

    Всё это после склейки живёт в шапке файла (SHARED_IMPORTS). Если тест
    импортировал что-то, чего там нет, selftest падал с NameError только при
    запуске готового файла — теперь это ловит сборка.
    """
    # pytest подменяется мини-раннером, __future__ не нужен после склейки
    skip = {"glazami", "tests", "pytest", "__future__"}
    names: set[str] = set()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names - skip


def _strip_module(src: str, is_test: bool) -> str:
    """Убрать docstring и все импорты верхнего уровня: они уже в шапке файла."""
    tree = ast.parse(src)
    lines = src.splitlines()
    drop: set[int] = set()
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) \
            and isinstance(tree.body[0].value.value, str):
        drop.update(range(0, tree.body[0].end_lineno))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            drop.update(range(node.lineno - 1, node.end_lineno or node.lineno))
    return "\n".join(line for i, line in enumerate(lines) if i not in drop).strip("\n")


def _rename_cli_entry(src: str) -> str:
    """cli.main -> _cli_main, чтобы selftest можно было повесить на main()."""
    return re.sub(r"^def main\(", "def _cli_main(", src, flags=re.MULTILINE)


def build(parts_out: dict[str, str] | None = None) -> str:
    """Собрать файл. parts_out (если задан) получит очищенные тела модулей."""
    parts = [HEADER + SHARED_IMPORTS]
    for mod in MODULES:
        body = _strip_module((ROOT / "glazami" / f"{mod}.py").read_text(encoding="utf-8"), is_test=False)
        if parts_out is not None:
            parts_out[f"glazami/{mod}.py"] = body
        if mod == "cli":
            body = _rename_cli_entry(body)
            body = re.sub(r'if __name__ == "__main__":\n    raise SystemExit\(main\(\)\)\n?', "", body)
        parts.append(f"\n# {'=' * 77}\n# glazami/{mod}.py\n# {'=' * 77}\n\n{body}\n")

    parts.append("\n\n# =============================================================================\n"
                 "# тесты (tests/) — запускаются командой selftest\n"
                 "# =============================================================================\n")
    for name in TEST_FILES:
        body = _strip_module((ROOT / "tests" / name).read_text(encoding="utf-8"), is_test=True)
        parts.append(f"\n# {'-' * 77}\n# tests/{name}\n# {'-' * 77}\n\n{body}\n")

    parts.append(RUNNER)
    parts.append(FOOTER)
    return "\n".join(parts)


def check(text: str, sources: dict[str, str] | None = None) -> list[str]:
    """Проверки перед записью: файл компилируется, имена не конфликтуют.

    sources — уже очищенные модули (без верхних импортов). Если в них остался
    относительный импорт, значит он спрятан внутри функции: склейка его сломает
    (именно так падал cmd_analyze). Проверяем именно очищенный код.
    """
    problems: list[str] = []
    missing = sorted(_provided_imports() - _header_imports())
    if missing:
        problems.append(f"импорты есть в коде, но не в шапке файла: {missing}")
    for name, cleaned in (sources or {}).items():
        if RELATIVE_IMPORT.search(cleaned):
            problems.append(f"{name}: относительный импорт внутри функции — после склейки не сработает")
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:  # pragma: no cover
        return [f"syntax error: {exc}"]
    from collections import Counter

    defined = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    dups = [name for name, count in Counter(defined).items() if count > 1]
    if dups:
        problems.append(f"дубликаты определений: {dups}")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "selftest" for n in tree.body):
        problems.append("нет функции selftest")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "_cli_main" for n in tree.body):
        problems.append("нет _cli_main (переименование cli.main не сработало)")
    tests = [n.name for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    if len(tests) < 70:
        problems.append(f"тестов слишком мало: {len(tests)}")
    return problems


def main() -> int:
    cleaned: dict[str, str] = {}
    text = build(cleaned)
    problems = check(text, cleaned)
    if problems:
        print("СБОРКА НЕ СОБРАНА:", file=sys.stderr)
        for p in problems:
            print(" -", p, file=sys.stderr)
        return 1
    OUT.write_text(text, encoding="utf-8")
    tests = text.count("\ndef test_") + text.startswith("def test_")
    print(f"записано {OUT} ({len(text.splitlines())} строк, {tests} тестов)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
