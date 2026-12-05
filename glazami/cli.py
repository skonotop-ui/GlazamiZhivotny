"""Командный интерфейс: ``glazami <команда>``.

Команды:
  size       калькулятор размера позиции по риску
  download   скачать публичные данные (курсы ФРС H.10)
  data       показать качество загруженных данных
  backtest   прогон стратегии на истории
  validate   перебор параметров, walk-forward, Монте-Карло
  compare    фиксированный риск против мартингейла на тех же сигналах
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import MartingaleRisk, run_backtest
from .config import BacktestParams, RiskParams, StrategyParams
from .data import (
    EXTENDED_SYMBOLS,
    MAJOR_SYMBOLS,
    MarketData,
    download_sample_data,
    load_ohlc_dir,
    load_sample_universe,
    stale_runs,
    synthetic_market_data,
)
from .metrics import deflated_sharpe_ratio, dollar_beta, information_ratio, performance_summary
from .report import format_monte_carlo, format_report, plot_comparison, plot_report
from .validation import bootstrap_consistency, default_grid, monte_carlo, run_grid, walk_forward

DEFAULT_DELAY = {"sample": 2, "ohlc": 1, "synthetic": 1}


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", choices=("sample", "ohlc", "synthetic"), default="sample", help="источник данных")
    parser.add_argument("--data", default="data", help="директория с данными")
    parser.add_argument(
        "--universe",
        choices=("major", "extended", "all"),
        default="extended",
        help="major — 10 мажоров; extended — мажоры + развивающиеся; all — все доступные",
    )
    parser.add_argument("--symbols", default=None, help="список инструментов через запятую")
    parser.add_argument("--pattern", default="*.csv", help="шаблон файлов для --source ohlc")
    parser.add_argument("--start", default=None, help="дата начала, ГГГГ-ММ-ДД (по умолчанию 1999-01-01 для sample)")
    parser.add_argument("--end", default=None, help="дата окончания, ГГГГ-ММ-ДД")
    parser.add_argument("--signal", choices=("tsmom", "breakout"), default="breakout")
    parser.add_argument("--lookbacks", default="20,60,120,250", help="горизонты тренда, дней, через запятую")
    parser.add_argument("--atr-period", type=int, default=20)
    parser.add_argument(
        "--risk-atr",
        type=float,
        default=None,
        help="вручную задать 1R в ATR; по умолчанию 1R = стоп (0 — тоже «как стоп»)",
    )
    parser.add_argument("--stop-atr", type=float, default=8.0, help="скользящий стоп в ATR; 0 — без стопа")
    parser.add_argument("--delay", type=int, default=None, help="задержка исполнения, баров")
    parser.add_argument("--equity", type=float, default=100_000.0, help="начальный капитал")
    parser.add_argument(
        "--rf",
        type=float,
        default=3.0,
        help="безрисковая ставка для Sharpe, %% годовых; 0 — «сырой» Sharpe",
    )
    parser.add_argument("--risk", type=float, default=1.0, help="риск на сделку (1R), процент капитала")
    parser.add_argument("--max-heat", type=float, default=6.0, help="суммарный риск до стопов, процент капитала")
    parser.add_argument(
        "--swap-penalty",
        type=float,
        default=0.5,
        help="надбавка брокера к свопу, %% годовых; 0 — только разница ставок ЦБ",
    )
    parser.add_argument(
        "--max-dollar-net",
        type=int,
        default=6,
        help="максимум нетто-позиций в одну сторону по доллару (0 — выключить)",
    )
    parser.add_argument(
        "--max-corr-heat",
        type=float,
        default=10.0,
        help="риск с учётом корреляций (sqrt(w'Cw)), процент; 0 — выключить",
    )
    parser.add_argument("--max-leverage", type=float, default=5.0, help="лимит валового рычага")
    parser.add_argument("--target-vol", type=float, default=10.0, help="целевая волатильность портфеля, процент; 0 — выключить")
    parser.add_argument(
        "--daily-loss-limit",
        type=float,
        default=15.0,
        help="дневной лимит потерь, %%; 0 — выключить (5%% на дневных данных не срабатывает)",
    )
    parser.add_argument("--max-dd-stop", type=float, default=0.0, help="остановка при просадке, процент; 0 — выключить")


def _universe_symbols(args: argparse.Namespace) -> list[str] | None:
    if args.symbols:
        return [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if args.universe == "major":
        return list(MAJOR_SYMBOLS)
    if args.universe == "extended":
        return list(MAJOR_SYMBOLS) + list(EXTENDED_SYMBOLS)
    return None


def _load_data(args: argparse.Namespace) -> MarketData:
    if args.source == "synthetic":
        return synthetic_market_data()
    if args.source == "ohlc":
        return load_ohlc_dir(args.data, pattern=args.pattern)
    # До 1999 года курсы развивающихся стран в H.10 часто были официальными, а не рыночными,
    # поэтому по умолчанию расчёт начинается с 1999 года (евро, рыночные курсы).
    if args.start is None:
        args.start = "1999-01-01"
    return load_sample_universe(args.data, symbols=_universe_symbols(args))


def _strategy(args: argparse.Namespace) -> StrategyParams:
    lookbacks = tuple(int(x) for x in args.lookbacks.split(",") if x.strip())
    risk_atr = None if args.risk_atr is None or args.risk_atr <= 0 else args.risk_atr
    return StrategyParams(
        signal=args.signal,
        lookbacks=lookbacks,
        atr_period=args.atr_period,
        risk_atr=risk_atr,
        stop_atr=None if args.stop_atr <= 0 else args.stop_atr,
    )


def _risk(args: argparse.Namespace, **overrides) -> RiskParams:
    params = dict(
        initial_equity=args.equity,
        risk_per_trade=args.risk / 100.0,
        max_portfolio_heat=args.max_heat / 100.0 if args.max_heat > 0 else None,
        max_correlated_heat=args.max_corr_heat / 100.0 if args.max_corr_heat > 0 else None,
        max_dollar_net=args.max_dollar_net if args.max_dollar_net > 0 else None,
        max_gross_leverage=args.max_leverage if args.max_leverage > 0 else None,
        target_vol=args.target_vol / 100.0 if args.target_vol > 0 else None,
        daily_loss_limit=args.daily_loss_limit / 100.0 if args.daily_loss_limit > 0 else None,
        max_drawdown_stop=args.max_dd_stop / 100.0 if args.max_dd_stop > 0 else None,
        swap_penalty=args.swap_penalty / 100.0,
    )
    params.update(overrides)
    return RiskParams(**params)


def _window(data: MarketData, args: argparse.Namespace, warmup: int) -> tuple[MarketData, BacktestParams]:
    """Вырезать период [start, end], оставив перед ним warmup баров для индикаторов."""
    index = data.close.index
    lo = 0 if args.start is None else int(index.searchsorted(pd.Timestamp(args.start)))
    hi = len(index) if args.end is None else int(index.searchsorted(pd.Timestamp(args.end), side="right"))
    lo = max(0, min(lo, len(index)))
    hi = max(lo + 1, min(hi, len(index)))
    w = min(warmup, lo)
    delay = args.delay if args.delay is not None else DEFAULT_DELAY[args.source]
    return data.iloc(lo - w, hi), BacktestParams(warmup=w, execution_delay=max(int(delay), 1))


def cli_warmup(strategy: StrategyParams) -> int:
    """Баров истории до начала торговли.

    Нужен полный горизонт пробоя/моментума, устойчивый ATR и разогрев
    скользящего состояния сигнала, иначе первые месяцы считаются по неполной
    истории. Лишние бары бесплатны: они только отрезаются слева.
    """
    return max(max(strategy.lookbacks), 60) + 2 * strategy.atr_period + 2


def _title(args: argparse.Namespace, data: MarketData) -> str:
    stop = "без стопа" if args.stop_atr <= 0 else f"стоп {args.stop_atr:g}×ATR"
    risk_unit = "1R = стоп" if args.risk_atr is None or args.risk_atr <= 0 else f"1R = {args.risk_atr:g}×ATR"
    data_note = "закрытия (OHLC синтезирован)" if data.close_only else "OHLC"
    return (
        f"Бэктест: {args.signal} ({args.lookbacks}), {stop}, {risk_unit}, риск {args.risk:g}%/сделку, "
        f"цель вол. {args.target_vol:g}%  [{data.name}, {len(data.symbols)} инстр., {data_note}]"
    )


# ---------------------------------------------------------------------------
# Команды
# ---------------------------------------------------------------------------
def cmd_size(args: argparse.Namespace) -> int:
    pair = args.pair.upper().replace("/", "").replace("-", "")
    if len(pair) != 6:
        print(f"Некорректная пара: {args.pair}", file=sys.stderr)
        return 2
    base, quote = pair[:3], pair[3:]
    pip = 0.01 if quote == "JPY" else 0.0001
    lot_units = 100_000.0
    if quote == "USD":
        pip_value = lot_units * pip
    elif base == "USD":
        if args.price is None or args.price <= 0:
            print("Для пар с базой USD нужна цена (--price).", file=sys.stderr)
            return 2
        pip_value = lot_units * pip / args.price
    else:
        if args.quote_usd is None or args.quote_usd <= 0:
            print(f"Для кросса {pair} укажите --quote-usd (USD за 1 {quote}).", file=sys.stderr)
            return 2
        pip_value = lot_units * pip * args.quote_usd

    risk_dollars = args.equity * args.risk / 100.0
    lots_raw = risk_dollars / (args.stop_pips * pip_value)
    lots = math.floor(lots_raw * 100.0) / 100.0
    print(f"Пара:               {pair}")
    print(f"Капитал:            {args.equity:,.2f}   риск {args.risk:g}% = {risk_dollars:,.2f} USD")
    print(f"Стоп:               {args.stop_pips:g} п.   стоимость пункта на лот {pip_value:,.2f} USD")
    print(f"Размер:             {lots:.2f} лота ({lots * lot_units:,.0f} единиц)")
    print(f"Фактический риск:   {lots * args.stop_pips * pip_value:,.2f} USD")
    print(f"Серия из 10 убытков подряд: −{10 * args.risk:g}% капитала (при мартингейле счёт обнуляется)")
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    try:
        saved = download_sample_data(args.data)
    except OSError as exc:
        print(f"Не удалось скачать: {exc}", file=sys.stderr)
        return 1
    for path in saved:
        print(f"Сохранено: {path}")
    return 0


def cmd_data(args: argparse.Namespace) -> int:
    data = _load_data(args)
    report = data.quality_report()
    print(f"Источник: {data.name}   инструментов: {len(data.symbols)}   баров: {len(data)}")
    print(report.to_string(float_format=lambda x: f"{x:.4f}"))
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    data = _load_data(args)
    strategy = _strategy(args)
    window, bt = _window(data, args, cli_warmup(strategy))
    result = run_backtest(window, strategy, _risk(args), bt)
    summary = performance_summary(result, rf=args.rf / 100.0)
    if data.close_only:
        print(
            "ВНИМАНИЕ: данные только с ценами закрытия. ATR скорректирован на типичный\n"
            "внутридневной размах, но стопы исполняются по закрытию, а не внутри бара."
        )
    print(format_report(summary, _title(args, data)))
    if args.plot:
        path = plot_report(result, args.plot, _title(args, data))
        print(f"\nГрафик: {path}")
    if args.json:
        import json

        payload = {k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in summary.items()}
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON: {args.json}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    """Разложить результат: сколько в нём стратегии, а сколько — просто доллара."""
    data = _load_data(args)
    strategy = _strategy(args)
    window, bt = _window(data, args, cli_warmup(strategy))
    result = run_backtest(window, strategy, _risk(args), bt)
    rf = args.rf / 100.0
    summary = performance_summary(result, rf=rf)

    # долларовый фактор: равновзвешенная корзина всех инструментов
    dollar = window.close.pct_change().mean(axis=1).reindex(result.returns.index).fillna(0.0)
    beta = dollar_beta(result.returns, dollar)
    ir = information_ratio(result.returns, dollar)
    r_pair = result.returns.dropna().align(dollar.dropna(), join="inner")
    corr = float(np.corrcoef(r_pair[0], r_pair[1])[0, 1]) if len(r_pair[0]) > 2 else float("nan")

    print(format_report(summary, _title(args, data) + f"  [Sharpe с rf {args.rf:g}%]"))
    print()
    print("Разложение результата")
    print("-" * 78)
    print(f"Безрисковая ставка:        {args.rf:g}% годовых")
    print(f"Sharpe с rf:               {summary['sharpe']:+.2f}   (без rf: {summary['sharpe_net']:+.2f})")
    print(f"Бета к корзине валют:      {beta:+.2f}")
    print(f"Доля дисперсии от корзины: {corr ** 2:.0%}")
    print(f"Информационный коэффициент: {ir:+.2f}   (доходность сверх корзины на единицу отклонения)")
    if not np.isfinite(ir) or abs(ir) < 0.15:
        print("Вывод: результат почти неотличим от простого удержания корзины валют.")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    data = _load_data(args)
    base_strategy = _strategy(args)
    window, bt = _window(data, args, cli_warmup(base_strategy))
    risk = _risk(args)

    lookbacks = [
        tuple(int(x) for x in part.split(",") if x.strip())
        for part in args.grid_lookbacks.split(";")
        if part.strip()
    ]
    stop_atrs: list[float | None] = []
    for token in args.grid_stops.split(","):
        token = token.strip().lower()
        if not token:
            continue
        stop_atrs.append(None if token in ("none", "нет", "0") else float(token))
    signals = tuple(s.strip() for s in args.grid_signals.split(",") if s.strip())
    grid = default_grid(lookbacks=lookbacks, stop_atrs=tuple(stop_atrs), signals=signals, risk_atr=args.risk_atr)

    started = time.time()
    grid_df = run_grid(window, grid, risk, bt, n_jobs=args.jobs)
    print(f"Перебор параметров на всей выборке ({len(grid)} вариантов, {time.time() - started:.1f} с)")
    print("-" * 78)
    print(grid_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    sharpes = grid_df["sharpe"].dropna()
    print(
        f"\nSharpe по вариантам: медиана {sharpes.median():.2f}, минимум {sharpes.min():.2f}, "
        f"доля прибыльных {float((grid_df['final_equity'] > risk.initial_equity).mean()):.0%}"
    )

    started = time.time()
    wf = walk_forward(
        window,
        grid,
        risk,
        bt,
        is_days=args.is_days,
        oos_days=args.oos_days,
        step=args.oos_days,
        n_jobs=args.jobs,
    )
    print(f"\nWalk-forward: in-sample {args.is_days} дн., out-of-sample {args.oos_days} дн. ({time.time() - started:.1f} с)")
    print("-" * 78)
    sel = wf.selections[
        ["fold", "oos_start", "oos_end", "signal", "lookbacks", "stop_atr", "is_sharpe", "oos_sharpe", "oos_return"]
    ]
    print(sel.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    ws = wf.summary()
    print(
        f"\nТолько out-of-sample: CAGR {ws['cagr']:.2%}   вол. {ws['vol']:.2%}   Sharpe {ws['sharpe']:.2f}   "
        f"t-стат {ws['t_stat']:.2f}   макс. просадка {ws['max_drawdown']:.1%}   лет {ws['years']:.1f}"
    )

    # поправка на перебор: Sharpe против числа испробованных вариантов
    sr_variance = float(sharpes.var(ddof=1)) / 252.0 if len(sharpes) > 1 else None
    dsr = deflated_sharpe_ratio(wf.oos_returns, n_trials=len(grid), sr_variance=sr_variance)
    print(f"Deflated Sharpe Ratio (out-of-sample, {len(grid)} испытаний): {dsr:.2f}")

    result = run_backtest(window, base_strategy, risk, bt)
    mc = monte_carlo(result.returns, n_sims=args.mc_sims, seed=args.seed)
    consistency = bootstrap_consistency(result.returns, mc["block_days"], n_sims=min(args.mc_sims, 1000), seed=args.seed)
    mc["consistency_error"] = consistency["methods"][mc["method"]]["relative_error"]
    print()
    print(format_monte_carlo(mc))
    if args.plot:
        path = plot_report(result, args.plot, _title(args, data))
        print(f"\nГрафик: {path}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    data = _load_data(args)
    strategy = _strategy(args)
    window, bt = _window(data, args, cli_warmup(strategy))

    fixed = run_backtest(window, strategy, _risk(args), bt)

    # мартингейл: тот же сигнал, но риск удваивается после каждого убытка;
    # портфельные ограничители (heat, целевая волатильность) отключены.
    guarded = bool(args.martingale_guards)
    martingale_risk = _risk(
        args,
        risk_per_trade=args.martingale_base / 100.0,
        max_portfolio_heat=None if not guarded else _risk(args).max_portfolio_heat,
        target_vol=None if not guarded else _risk(args).target_vol,
        max_gross_leverage=args.martingale_leverage,
        daily_loss_limit=None,
        max_drawdown_stop=None,
    )
    schedule = MartingaleRisk(
        base_fraction=args.martingale_base / 100.0,
        multiplier=2.0,
        max_fraction=args.martingale_cap / 100.0,
    )
    martingale = run_backtest(window, strategy, martingale_risk, bt, schedule=schedule)

    # rf обязателен: иначе compare показывает «сырой» Sharpe, а backtest рядом —
    # честный с безрисковой ставкой, и две команды расходятся в оценке.
    fixed_summary = performance_summary(fixed, rf=args.rf / 100.0)
    martingale_summary = performance_summary(martingale, rf=args.rf / 100.0)
    print(format_report(fixed_summary, "Фиксированный риск + контроль портфеля"))
    print()
    guards = " с портфельными лимитами" if guarded else " без портфельных лимитов"
    print(
        format_report(
            martingale_summary,
            f"Мартингейл: база {args.martingale_base:g}%, удвоение, потолок {args.martingale_cap:g}%{guards}",
        )
    )
    print()
    print("Итог сравнения")
    print("-" * 78)
    print(
        f"Капитал:      фиксированный риск {fixed_summary['final_equity']:,.0f}   "
        f"мартингейл {martingale_summary['final_equity']:,.0f}"
    )
    print(
        f"Просадка:     фиксированный риск {fixed_summary['max_drawdown']:.1%}   "
        f"мартингейл {martingale_summary['max_drawdown']:.1%}"
    )
    print(
        f"Худший день:  фиксированный риск {fixed_summary['tail_worst_day']:.1%}   "
        f"мартингейл {martingale_summary['tail_worst_day']:.1%}"
    )
    if martingale_summary["ruin_date"] is not None:
        print(f"Мартингейл обнулил счёт: {martingale_summary['ruin_date']}, через {martingale_summary['years']:.1f} года")
    elif martingale_summary["max_drawdown"] <= -0.9:
        print("Мартингейл не обнулился, но терял более 90% капитала от пика")
    else:
        print("На этом отрезке мартингейл выжил — это вопрос траектории, а не отсутствия риска")
    if args.plot:
        path = plot_comparison(
            {"Фиксированный риск": fixed, "Мартингейл": martingale},
            args.plot,
            "Один и тот же сигнал: фиксированный риск против мартингейла",
        )
        print(f"\nГрафик: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="glazami", description="Диверсифицированный тренд-фолловинг с контролем риска")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("size", help="калькулятор размера позиции по риску")
    p.add_argument("--equity", type=float, required=True, help="капитал счёта")
    p.add_argument("--risk", type=float, default=0.5, help="риск на сделку, процент")
    p.add_argument("--stop-pips", type=float, required=True, help="расстояние до стопа, пунктов")
    p.add_argument("--pair", default="EURUSD")
    p.add_argument("--price", type=float, default=None, help="текущая цена (для пар с базой USD)")
    p.add_argument("--quote-usd", type=float, default=None, help="USD за единицу валюты котировки (для кроссов)")
    p.set_defaults(func=cmd_size)

    p = sub.add_parser("download", help="скачать публичные данные (курсы ФРС H.10)")
    p.add_argument("--data", default="data")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("data", help="показать качество данных")
    _add_common(p)
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("backtest", help="прогон стратегии на истории")
    _add_common(p)
    p.add_argument("--plot", default=None, help="путь для PNG-графика")
    p.add_argument("--json", default=None, help="путь для JSON-сводки")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("validate", help="перебор параметров, walk-forward, Монте-Карло")
    _add_common(p)
    p.add_argument("--grid-lookbacks", default="20,60,120,250;60,120,250;50,100,200", help="варианты горизонтов через ';'")
    p.add_argument("--grid-stops", default="6,8,10,none", help="варианты стопа в ATR через запятую (none — без стопа)")
    p.add_argument("--grid-signals", default="tsmom,breakout")
    p.add_argument("--is-days", type=int, default=1260)
    p.add_argument("--oos-days", type=int, default=252)
    p.add_argument("--mc-sims", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--plot", default=None)
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("analyze", help="разложение результата: стратегия или долларовый фактор")
    _add_common(p)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("compare", help="фиксированный риск против мартингейла")
    _add_common(p)
    p.add_argument("--martingale-base", type=float, default=0.5, help="базовый риск мартингейла, процент")
    p.add_argument("--martingale-cap", type=float, default=4.0, help="потолок риска после серии убытков, процент")
    p.add_argument("--martingale-leverage", type=float, default=100.0, help="допустимый рычаг (маржа)")
    p.add_argument(
        "--martingale-guards",
        action="store_true",
        help="оставить мартингейлу портфельные лимиты (heat, целевая волатильность)",
    )
    p.add_argument("--plot", default=None)
    p.set_defaults(func=cmd_compare)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
