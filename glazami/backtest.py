"""Движок бэктеста.

Правила исполнения (без заглядывания в будущее):
  * сигнал считается на закрытии бара t;
  * приказ исполняется на открытии бара t+1 (для данных только с close — по close t+1);
  * стоп проверяется внутри бара по high/low; если открытие уже за стопом,
    сделка закрывается по открытию (гэп);
  * издержки: половина спреда + проскальзывание на каждой стороне, комиссия, керри.

Контроль риска на уровне портфеля:
  * фиксированный риск на сделку: 1R = стоп (stop_atr * ATR), поэтому
    потеря при полном стопе равна заявленному риску;
  * лимит суммарного риска открытых позиций (heat);
  * лимит валового рычага;
  * целевая волатильность портфеля (ковариация со сжатием);
  * дневной лимит потерь (пауза) и остановка при заданной просадке.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from .config import BacktestParams, RiskParams, StrategyParams
from .data import MarketData
from .sizing import ex_ante_vol, round_down, shrunk_covariance
from .strategy import compute_signals

TRADE_COLUMNS = [
    "symbol",
    "side",
    "units",
    "entry_date",
    "exit_date",
    "bars_held",
    "entry_price",
    "exit_price",
    "gross_pnl",
    "carry",
    "costs",
    "net_pnl",
    "risk_dollars",
    "r_multiple",
    "entry_equity",
    "reason",
]


class RiskSchedule(Protocol):
    """Правило, задающее долю капитала под риском на следующую сделку."""

    def next_fraction(self) -> float: ...

    def record(self, pnl: float, r_multiple: float) -> None: ...


@dataclass
class FixedRisk:
    """Фиксированный процент риска — базовый режим системы."""

    fraction: float

    def next_fraction(self) -> float:
        return float(self.fraction)

    def record(self, pnl: float, r_multiple: float) -> None:
        return None


@dataclass
class MartingaleRisk:
    """Мартингейл: удвоение риска после каждого убытка, сброс после прибыли.

    Используется только для сравнения — в системе не применяется.
    """

    base_fraction: float
    multiplier: float = 2.0
    max_fraction: float = 1.0
    losses: int = 0

    def next_fraction(self) -> float:
        return float(min(self.base_fraction * self.multiplier**self.losses, self.max_fraction))

    def record(self, pnl: float, r_multiple: float) -> None:
        self.losses = 0 if pnl > 0 else self.losses + 1


@dataclass
class BacktestResult:
    equity: pd.Series
    cash: pd.Series
    returns: pd.Series
    gross_leverage: pd.Series
    heat: pd.Series
    estimated_heat: pd.Series
    heat_correlated: pd.Series
    dollar_net: pd.Series
    n_positions: pd.Series
    positions: pd.DataFrame
    trades: pd.DataFrame
    events: pd.DataFrame
    ruin_date: pd.Timestamp | None
    stopped_date: pd.Timestamp | None
    strategy: StrategyParams
    risk: RiskParams
    backtest: BacktestParams
    symbols: list[str]


def auto_warmup(strategy: StrategyParams, bt: BacktestParams) -> int:
    """Сколько баров нужно, чтобы сигналы и ковариация были определены."""
    return max(max(strategy.lookbacks), strategy.atr_period, bt.cov_lookback) + 2


def run_backtest(
    data: MarketData,
    strategy: StrategyParams | None = None,
    risk: RiskParams | None = None,
    bt: BacktestParams | None = None,
    schedule: RiskSchedule | None = None,
) -> BacktestResult:
    strategy = strategy or StrategyParams()
    risk = risk or RiskParams()
    bt = bt or BacktestParams()
    if schedule is None:
        schedule = FixedRisk(risk.risk_per_trade)

    signals = compute_signals(data, strategy)
    index = data.close.index
    symbols = list(data.close.columns)
    n_bars, n_inst = len(index), len(symbols)
    if n_bars < 3:
        raise ValueError("not enough bars to run a backtest")

    o = data.open.to_numpy(dtype=float)
    h = data.high.to_numpy(dtype=float)
    l = data.low.to_numpy(dtype=float)
    c = data.close.to_numpy(dtype=float)
    target = signals.target.to_numpy(dtype=float)
    conviction = signals.conviction.to_numpy(dtype=float)
    atr_arr = signals.atr.to_numpy(dtype=float)
    use_stop = strategy.stop_atr is not None

    specs = [data.instruments[s] for s in symbols]
    pv = np.array([s.point_value for s in specs], dtype=float)
    lot_step = np.array([s.lot_step for s in specs], dtype=float)
    half_cost = np.array([(s.spread_bps / 2.0 + s.slippage_bps) * 1e-4 for s in specs])
    comm_rate = np.array([s.commission_bps * 1e-4 for s in specs])
    carry_long = np.array([s.carry_long for s in specs]) / bt.annualization
    carry_short = np.array([s.carry_short for s in specs]) / bt.annualization

    warmup = bt.warmup if bt.warmup is not None else auto_warmup(strategy, bt)
    start = max(min(warmup, n_bars - 1), 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        rets = c[1:] / c[:-1] - 1.0

    # --- состояние портфеля -------------------------------------------------
    units = np.zeros(n_inst)
    entry_mid = np.zeros(n_inst)
    entry_fill = np.zeros(n_inst)
    stop = np.zeros(n_inst)
    has_stop = np.zeros(n_inst, dtype=bool)
    risk_dist = np.zeros(n_inst)
    extreme = np.zeros(n_inst)
    entry_idx = np.zeros(n_inst, dtype=int)
    entry_equity = np.zeros(n_inst)
    risk_dollars = np.zeros(n_inst)
    entry_comm = np.zeros(n_inst)
    carry_paid = np.zeros(n_inst)  # накопленный своп по открытой позиции (+ доход)
    last_close = np.full(n_inst, np.nan)

    # приказы: индекс бара исполнения -> список (direction, exit, risk, stop, conviction)
    orders: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}

    def place_order(
        exec_bar: int,
        direction: np.ndarray,
        force_exit: np.ndarray,
        unit_risk: np.ndarray,
        stop_distance: np.ndarray,
        conv: np.ndarray,
    ) -> None:
        orders.setdefault(exec_bar, []).append(
            (direction.copy(), force_exit.copy(), unit_risk.copy(), stop_distance.copy(), conv.copy())
        )

    cash = float(risk.initial_equity)
    equity_prev = cash
    peak = cash
    pause_until = 0
    ruined = False
    stopped = False
    ruin_date: pd.Timestamp | None = None
    stopped_date: pd.Timestamp | None = None

    equity = np.full(n_bars, np.nan)
    cash_series = np.full(n_bars, np.nan)
    gross = np.zeros(n_bars)
    heat = np.zeros(n_bars)
    estimated_heat = np.zeros(n_bars)
    heat_corr = np.zeros(n_bars)
    dollar_net = np.zeros(n_bars)
    npos = np.zeros(n_bars, dtype=int)
    pos_hist = np.zeros((n_bars, n_inst))
    trades: list[dict] = []
    events: list[dict] = []

    cov_cache_t = -1
    cov_cache: np.ndarray | None = None

    def get_cov(t: int) -> np.ndarray:
        nonlocal cov_cache_t, cov_cache
        if cov_cache_t != t:
            lo = max(0, t - 1 - bt.cov_lookback)
            hi = max(0, t - 1)
            cov_cache = shrunk_covariance(rets[lo:hi], bt.cov_shrinkage)
            cov_cache_t = t
        assert cov_cache is not None
        return cov_cache

    def position_risk(j: int, px: float) -> float:
        """Текущий риск позиции j в деньгах — расстояние до жёсткого стопа.

        На входе 1R = расстояние до стопа, поэтому heat равен risk_dollars.
        Дальше расстояние до стопа меняется вместе с ценой, и heat может быть
        и меньше, и больше входного риска: при уходе в прибыль стоп уезжает за
        ценой, и до него становится дальше.

        Для позиции без стопа возвращается NaN: без стопа «риска до стопа» не
        существует, и подмешивать к нему входной 1R — значит выдавать оценку за
        факт. Такие позиции отдельно считает estimated_position_risk.
        """
        if not has_stop[j]:
            return float("nan")
        if units[j] > 0:
            return units[j] * max(0.0, px - stop[j]) * pv[j]
        return -units[j] * max(0.0, stop[j] - px) * pv[j]

    def estimated_position_risk(j: int) -> float:
        """Риск позиции без жёсткого стопа, оценённый по входному расстоянию.

        Это не соблюдаемый риск, а допущение: стоп ставится только мысленно.
        """
        return abs(units[j]) * risk_dist[j] * pv[j]

    def heat_for_cap(j: int, px: float) -> float:
        """Сколько риска резервировать под позицию в лимитах портфеля.

        В отчёте heat и estimated_heat разделены, но лимиту нужен числовой
        ответ для каждой позиции. Без стопа берём входную оценку: иначе лимит
        молча перестал бы видеть такие позиции и пропускал бы их бесконечно.
        """
        hard = position_risk(j, px)
        return hard if np.isfinite(hard) else estimated_position_risk(j)

    def correlated_risk(total_risk: float, t: int) -> float:
        """Риск портфеля с учётом корреляций: sqrt(w' C w).

        Сумма рисков до стопов (heat) считает позиции независимыми. На Форексе
        они двигаются вместе: «семь независимых сделок» часто одна ставка на
        доллар. Здесь риски взвешиваются корреляционной матрицей доходностей.
        """
        open_idx = np.flatnonzero(units != 0)
        if len(open_idx) == 0 or total_risk <= 0:
            return 0.0
        risks = np.array([abs(position_risk(j, last_close[j])) for j in open_idx])
        # позиции без стопа в корреляционный риск не входят: их риск не соблюдается
        risks = np.where(np.isfinite(risks), risks, 0.0)
        cov = get_cov(t)
        sub = cov[np.ix_(open_idx, open_idx)]
        vol = np.sqrt(np.clip(np.diag(sub), 0.0, None))
        vol[vol <= 0] = 1e-12
        corr = sub / np.outer(vol, vol)
        np.fill_diagonal(corr, 1.0)
        signs = np.sign(units[open_idx])
        # риски одного знака складываются, противоположные — частично гасятся
        var = 0.0
        for a in range(len(open_idx)):
            for b in range(len(open_idx)):
                var += signs[a] * signs[b] * risks[a] * risks[b] * corr[a, b]
        return float(np.sqrt(max(var, 0.0)))

    # инструменты, где цена = USD за единицу ВАЛЮТЫ: лонг = короткий доллар.
    # Для пар вида USDXXX (не используются) знак был бы обратным.
    usd_leg = np.array([1.0 if s.endswith("USD") else (-1.0 if s.startswith("USD") else 0.0) for s in symbols])

    def dollar_net_after(i: int, direction: float) -> float:
        """Нетто-позиции в сторону доллара с учётом новой сделки по i (знак).

        +N значит N длинных валют против доллара (короткий доллар),
        -N — наоборот. Инструменты без долларовой ноги не учитываются.
        """
        net_now = float(np.sum(np.sign(units) * usd_leg))
        return net_now + direction * usd_leg[i]

    def close_position(i: int, t: int, price: float, reason: str) -> None:
        nonlocal cash
        side = 1.0 if units[i] > 0 else -1.0
        qty = abs(units[i])
        fill = price - side * price * half_cost[i]
        exit_comm = qty * price * pv[i] * comm_rate[i]
        # gross — по средним ценам без спреда и комиссий, net — то, что реально
        # осталось на счёте. costs = всё, что съели издержки, включая обе
        # комиссии; раньше комиссия выхода в это поле не попадала.
        gross_pnl = units[i] * (price - entry_mid[i]) * pv[i]
        # керри тоже издержка (или доход) сделки: без него costs показывал только
        # спред и комиссию, а своп — самая большая статья на Форексе
        net = units[i] * (fill - entry_fill[i]) * pv[i] - entry_comm[i] - exit_comm + carry_paid[i]
        cash += net
        r_mult = net / risk_dollars[i] if risk_dollars[i] > 0 else float("nan")
        trades.append(
            {
                "symbol": symbols[i],
                "side": int(side),
                "units": qty,
                "entry_date": index[entry_idx[i]],
                "exit_date": index[t],
                "bars_held": t - int(entry_idx[i]),
                "entry_price": entry_mid[i],
                "exit_price": price,
                "gross_pnl": gross_pnl,
                "carry": carry_paid[i],
                "costs": gross_pnl - net,
                "net_pnl": net,
                "risk_dollars": risk_dollars[i],
                "r_multiple": r_mult,
                "entry_equity": entry_equity[i],
                "reason": reason,
            }
        )
        schedule.record(net, r_mult)
        units[i] = 0.0
        entry_mid[i] = entry_fill[i] = stop[i] = extreme[i] = 0.0
        entry_equity[i] = risk_dollars[i] = entry_comm[i] = risk_dist[i] = carry_paid[i] = 0.0
        has_stop[i] = False
        entry_idx[i] = 0

    def open_position(
        i: int,
        t: int,
        price: float,
        direction: float,
        unit_risk: float,
        stop_distance: float,
        conv: float,
    ) -> bool:
        nonlocal cash
        if not np.isfinite(unit_risk) or unit_risk <= 0 or equity_prev <= 0:
            return False
        frac = schedule.next_fraction() * (conv if np.isfinite(conv) else 0.0)
        risk_budget = equity_prev * frac
        if risk_budget <= 0:
            return False
        wanted = risk_budget / (unit_risk * pv[i])

        # нетто-экспозиция к доллару: не даём всем сделкам стать одной ставкой
        if risk.max_dollar_net is not None and usd_leg[i] != 0.0:
            net = dollar_net_after(i, direction)
            if abs(net) > float(risk.max_dollar_net):
                return False

        # heat — текущий риск до стопа; новая позиция резервирует столько же,
        # иначе каждая сделка пробивает лимит в stop_atr / risk_atr раз
        # (актуально только при ручном risk_atr, отличном от стопа)
        heat_unit_risk = stop_distance if np.isfinite(stop_distance) else unit_risk
        if risk.max_portfolio_heat is not None:
            current_heat = 0.0
            for j in np.flatnonzero(units != 0):
                current_heat += heat_for_cap(j, last_close[j])
            room = risk.max_portfolio_heat * equity_prev - current_heat
            wanted = min(wanted, max(0.0, room) / (heat_unit_risk * pv[i]))

        # корреляционный лимит: та же логика, но позиции не считаются независимыми.
        # Решаем бисекцией, потому что при отрицательных корреляциях риск растёт
        # нелинейно и «комнаты» в долларах не существует.
        if risk.max_correlated_heat is not None:
            limit = risk.max_correlated_heat * equity_prev

            def _corr_with(size: float) -> float:
                idx_open = np.flatnonzero(units != 0)
                risks = [abs(heat_for_cap(j, last_close[j])) for j in idx_open] + [size * heat_unit_risk * pv[i]]
                signs = list(np.sign(units[idx_open])) + [direction]
                cov = get_cov(t)
                ids = list(idx_open) + [i]
                sub = cov[np.ix_(ids, ids)]
                vol = np.sqrt(np.clip(np.diag(sub), 0.0, None))
                vol[vol <= 0] = 1e-12
                corr = sub / np.outer(vol, vol)
                np.fill_diagonal(corr, 1.0)
                r = np.asarray(risks)
                sgn = np.asarray(signs)
                var = float(sgn @ (np.outer(r, r) * corr) @ sgn)
                return float(np.sqrt(max(var, 0.0)))

            if _corr_with(wanted) > limit:
                lo, hi = 0.0, wanted
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    if _corr_with(mid) > limit:
                        hi = mid
                    else:
                        lo = mid
                wanted = lo

        # лимит валового рычага
        if risk.max_gross_leverage is not None:
            current_gross = float(np.nansum(np.abs(units) * last_close * pv))
            room = risk.max_gross_leverage * equity_prev - current_gross
            wanted = min(wanted, max(0.0, room) / (price * pv[i]))

        # целевая волатильность портфеля
        if risk.target_vol is not None:
            cov = get_cov(t)
            base_w = np.nan_to_num(units * last_close * pv) / equity_prev
            unit_w = direction * price * pv[i] / equity_prev

            def vol_with(size: float) -> float:
                w = base_w.copy()
                w[i] = unit_w * size
                return ex_ante_vol(w, cov, bt.annualization)

            if vol_with(wanted) > risk.target_vol:
                lo, hi = 0.0, wanted
                for _ in range(24):
                    mid = 0.5 * (lo + hi)
                    if vol_with(mid) > risk.target_vol:
                        hi = mid
                    else:
                        lo = mid
                wanted = lo

        if wanted * unit_risk * pv[i] < risk.min_risk_fraction * risk_budget:
            return False
        qty = round_down(wanted, lot_step[i])
        if qty <= 0:
            return False

        fill = price + direction * price * half_cost[i]
        comm = qty * price * pv[i] * comm_rate[i]
        cash -= comm
        units[i] = direction * qty
        entry_mid[i] = price
        entry_fill[i] = fill
        has_stop[i] = bool(np.isfinite(stop_distance))
        stop[i] = fill - direction * stop_distance
        risk_dist[i] = unit_risk
        extreme[i] = fill
        entry_idx[i] = t
        entry_equity[i] = equity_prev
        risk_dollars[i] = qty * unit_risk * pv[i]
        entry_comm[i] = comm
        return True

    # --- основной цикл ------------------------------------------------------
    for t in range(n_bars):
        # 1. исполнение приказов, поданных на предыдущих закрытиях
        if t > 0:
            blocked = t < pause_until or stopped
            for direction, force_exit, unit_risk, stop_distance, conv in orders.pop(t, []):
                for i in np.flatnonzero((direction != 0) | force_exit):
                    if not (np.isfinite(o[t, i]) and np.isfinite(c[t, i])):
                        continue
                    if units[i] != 0 and (force_exit[i] or np.sign(units[i]) != direction[i]):
                        close_position(i, t, o[t, i], "exit" if force_exit[i] else "reverse")
                    if direction[i] != 0 and not force_exit[i] and units[i] == 0 and not blocked:
                        open_position(i, t, o[t, i], direction[i], unit_risk[i], stop_distance[i], conv[i])

        # 2. стопы внутри бара
        for i in np.flatnonzero(units != 0):
            if not has_stop[i]:
                continue
            if not np.isfinite(o[t, i]):
                continue
            # high/low по данным закрытий синтетические: исполнять по ним стоп
            # значит закрывать позиции по цене, которой на рынке не было.
            if data.close_only:
                # в этих данных open == close, поэтому гэп от внутридневного
                # движения не отличить: исполняем по наблюдённому закрытию.
                if units[i] > 0:
                    if c[t, i] <= stop[i]:
                        close_position(i, t, c[t, i], "stop_close_only")
                else:
                    if c[t, i] >= stop[i]:
                        close_position(i, t, c[t, i], "stop_close_only")
                continue
            if not (np.isfinite(l[t, i]) and np.isfinite(h[t, i])):
                continue
            if units[i] > 0:
                if o[t, i] <= stop[i]:
                    close_position(i, t, o[t, i], "stop_gap")
                elif l[t, i] <= stop[i]:
                    close_position(i, t, stop[i], "stop")
            else:
                if o[t, i] >= stop[i]:
                    close_position(i, t, o[t, i], "stop_gap")
                elif h[t, i] >= stop[i]:
                    close_position(i, t, stop[i], "stop")

        # 3. данные инструмента закончились — закрываем по последней цене
        for i in np.flatnonzero(units != 0):
            if not np.isfinite(c[t, i]) and np.isfinite(last_close[i]):
                close_position(i, t, last_close[i], "data_end")

        # 4. керри и оценка по закрытию
        finite = np.isfinite(c[t])
        last_close[finite] = c[t][finite]
        if t > 0:
            for i in np.flatnonzero(units != 0):
                rate = carry_long[i] if units[i] > 0 else carry_short[i]
                # надбавку брокера платим только там, где вообще есть своп
                if carry_long[i] != 0.0 or carry_short[i] != 0.0:
                    # carry_* уже поделены на число дней в году — надбавку тоже
                    rate -= risk.swap_penalty / bt.annualization
                # abs(units): carry_long/carry_short уже несут знак денежного потока
                # (получаем или платим). units даёт сторону и размер, но не знак
                # платежа — иначе шорт с отрицательным carry начинал бы зарабатывать
                # на свопе вместо того, чтобы его платить.
                amount = abs(units[i]) * last_close[i] * pv[i] * rate
                cash += amount
                carry_paid[i] += amount

        # 4b. скользящие стопы (Chandelier) двигаются только в пользу позиции;
        #     обновляем их до оценки риска, чтобы heat отражал актуальный стоп
        if use_stop:
            for i in np.flatnonzero(units != 0):
                a = atr_arr[t, i]
                if not (has_stop[i] and np.isfinite(a)):
                    continue
                # в close-only режиме экстремум берём по закрытию, а не по
                # синтетическому high/low: иначе стоп подтягивается к цене,
                # которой не было, и срабатывает раньше рынка.
                hi = c[t, i] if data.close_only else h[t, i]
                lo = c[t, i] if data.close_only else l[t, i]
                if not (np.isfinite(hi) and np.isfinite(lo)):
                    continue
                if units[i] > 0:
                    extreme[i] = max(extreme[i], hi)
                    stop[i] = max(stop[i], extreme[i] - float(strategy.stop_atr) * a)
                else:
                    extreme[i] = min(extreme[i], lo)
                    stop[i] = min(stop[i], extreme[i] + float(strategy.stop_atr) * a)

        unrealized = 0.0
        gross_notional = 0.0
        open_heat = 0.0
        open_estimated = 0.0
        for i in np.flatnonzero(units != 0):
            px = last_close[i]
            unrealized += units[i] * (px - entry_fill[i]) * pv[i]
            gross_notional += abs(units[i]) * px * pv[i]
            hard = position_risk(i, px)
            if np.isfinite(hard):
                open_heat += hard
            else:
                open_estimated += estimated_position_risk(i)

        eq = cash + unrealized
        # скользящие стопы обновляются ниже, но heat считается по актуальным
        equity[t] = eq
        cash_series[t] = cash
        gross[t] = gross_notional / eq if eq > 0 else 0.0
        heat[t] = open_heat / eq if eq > 0 else 0.0
        estimated_heat[t] = open_estimated / eq if eq > 0 else 0.0
        heat_corr[t] = correlated_risk(open_heat, t) / eq if eq > 0 else 0.0
        dollar_net[t] = float(np.sum(np.sign(units) * usd_leg))
        npos[t] = int(np.count_nonzero(units))
        pos_hist[t] = units

        if eq > peak:
            peak = eq

        if eq <= 0:
            ruined = True
            ruin_date = index[t]
            events.append({"date": index[t], "type": "ruin", "equity": eq, "drawdown": 1.0})
            break


        # 6. контроль риска: дневной лимит (пауза) и остановка по просадке
        if t >= start:
            dd = 1.0 - eq / peak
            # лимит реагирует на потерю капитала за бар, а не на то, остались ли
            # открытые позиции: убыток, закрытый внутри дня, — такой же убыток.
            if (
                risk.daily_loss_limit is not None
                and t > 0
                and eq < equity_prev * (1.0 - risk.daily_loss_limit)
            ):
                pause_until = max(pause_until, t + 1 + risk.pause_days)
                place_order(t + 1, np.zeros(n_inst), units != 0, np.zeros(n_inst), np.zeros(n_inst), np.zeros(n_inst))
                events.append({"date": index[t], "type": "daily_loss_limit", "equity": eq, "drawdown": dd})
            if risk.max_drawdown_stop is not None and not stopped and dd > risk.max_drawdown_stop:
                stopped = True
                stopped_date = index[t]
                orders.clear()  # снимаем ещё не исполненные приказы
                place_order(t + 1, np.zeros(n_inst), units != 0, np.zeros(n_inst), np.zeros(n_inst), np.zeros(n_inst))
                events.append({"date": index[t], "type": "max_drawdown_stop", "equity": eq, "drawdown": dd})

        # 7. сигналы на закрытии t -> исполнение на открытии t + execution_delay
        delay = max(int(bt.execution_delay), 1)
        if t >= start - delay and t + delay < n_bars and not ruined and not stopped:
            paused = (t + 1) < pause_until
            open_count = int(np.count_nonzero(units))
            direction = np.zeros(n_inst)
            unit_risk = np.full(n_inst, np.nan)
            stop_distance = np.full(n_inst, np.nan)
            conv = np.zeros(n_inst)
            for i in range(n_inst):
                tg = target[t, i]
                if not (np.isfinite(tg) and tg != 0 and np.isfinite(c[t, i])):
                    continue
                current = units[i]
                a = atr_arr[t, i]
                if not (np.isfinite(a) and a > 0):
                    continue
                opposite = current != 0 and np.sign(tg) != np.sign(current)
                if current != 0 and not opposite:
                    continue  # позиция уже в нужную сторону
                if paused:
                    if opposite:
                        # во время паузы только закрываем, и сразу
                        place_order(t + 1, np.zeros(n_inst), np.arange(n_inst) == i, np.zeros(n_inst), np.zeros(n_inst), np.zeros(n_inst))
                    continue
                if current == 0 and open_count >= risk.max_positions:
                    continue
                direction[i] = tg
                # 1R — это полный стоп: тогда потеря при стопе равна заявленному риску
                unit_risk[i] = strategy.risk_unit_atr() * a
                stop_distance[i] = float(strategy.stop_atr) * a if use_stop else np.inf
                conv[i] = conviction[t, i]
                if current == 0:
                    open_count += 1
            if np.any(direction != 0):
                place_order(t + delay, direction, np.zeros(n_inst, dtype=bool), unit_risk, stop_distance, conv)

        equity_prev = eq

    # --- результат ----------------------------------------------------------
    first = start - 1
    mask = np.isfinite(equity[first:])
    out_index = index[first:][mask]
    eq_series = pd.Series(equity[first:][mask], index=out_index, name="equity")
    return BacktestResult(
        equity=eq_series,
        cash=pd.Series(cash_series[first:][mask], index=out_index, name="cash"),
        returns=eq_series.pct_change(),
        gross_leverage=pd.Series(gross[first:][mask], index=out_index, name="gross_leverage"),
        heat=pd.Series(heat[first:][mask], index=out_index, name="heat"),
        estimated_heat=pd.Series(estimated_heat[first:][mask], index=out_index, name="estimated_heat"),
        heat_correlated=pd.Series(heat_corr[first:][mask], index=out_index, name="heat_correlated"),
        dollar_net=pd.Series(dollar_net[first:][mask], index=out_index, name="dollar_net"),
        n_positions=pd.Series(npos[first:][mask], index=out_index, name="n_positions"),
        positions=pd.DataFrame(pos_hist[first:][mask], index=out_index, columns=symbols),
        trades=pd.DataFrame(trades, columns=TRADE_COLUMNS),
        events=pd.DataFrame(events, columns=["date", "type", "equity", "drawdown"]),
        ruin_date=ruin_date,
        stopped_date=stopped_date,
        strategy=strategy,
        risk=risk,
        backtest=bt,
        symbols=symbols,
    )
