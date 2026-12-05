from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from glazami.backtest import FixedRisk, MartingaleRisk, run_backtest
from glazami.config import BacktestParams, Instrument, RiskParams, StrategyParams
from glazami.data import MarketData, synthetic_market_data
from glazami.metrics import max_drawdown_info


def scenario(n_instruments: int = 1, spread_bps: float = 0.0, slippage_bps: float = 0.0) -> MarketData:
    """Детерминированный сценарий: синусоида, пробой на баре 60, стоп на баре 62.

    Данные заканчиваются на баре 62, поэтому повторного входа после стопа нет.
    """
    n = 63
    idx = pd.bdate_range("2021-01-04", periods=n)
    i = np.arange(n)
    close = 100 + np.sin(i / 3.0)
    open_ = close.copy()
    high = close + 0.5
    low = close - 0.5
    close[60], open_[60], high[60], low[60] = 103.0, 102.0, 103.5, 101.5
    open_[61], high[61], low[61], close[61] = 103.0, 104.0, 102.5, 103.5
    open_[62], high[62], low[62], close[62] = 103.5, 103.6, 99.0, 100.0
    frames = {}
    instruments = {}
    for k in range(n_instruments):
        symbol = f"SYN{k}"
        frames[symbol] = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)
        instruments[symbol] = Instrument(
            symbol=symbol, point_value=1.0, contract_size=1.0, lot_step=1.0,
            spread_bps=spread_bps, slippage_bps=slippage_bps,
        )
    return MarketData.from_frames(frames, instruments, name="scenario")


BREAKOUT = StrategyParams(signal="breakout", lookbacks=(20,), risk_atr=2.0, stop_atr=2.0)
BT = BacktestParams(warmup=40)  # торговля начинается с бара 40, сигнал на 60-м успевает сработать


def test_single_trade_hits_stop_within_one_r():
    data = scenario()
    result = run_backtest(data, BREAKOUT, RiskParams(), BT)
    trades = result.trades
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["side"] == 1
    assert trade["reason"] == "stop"
    assert trade["entry_date"] == data.close.index[61]  # открытие бара после пробоя
    assert trade["exit_date"] == data.close.index[62]  # стоп внутри следующего бара
    assert -1.0001 <= trade["r_multiple"] < 0.0
    assert result.equity.iloc[-1] == pytest.approx(100_000 + trade["net_pnl"], rel=1e-12)


def test_risk_per_trade_is_respected():
    result = run_backtest(scenario(), BREAKOUT, RiskParams(), BT, schedule=FixedRisk(0.01))
    trade = result.trades.iloc[0]
    assert trade["risk_dollars"] == pytest.approx(1_000.0, rel=1e-3)  # размер округлён вниз до целых единиц
    # стоп сработал внутри бара без гэпа и издержек — убыток не превышает риск
    assert trade["net_pnl"] >= -trade["risk_dollars"] - 1e-6


def test_costs_reduce_pnl():
    free = run_backtest(scenario(), BREAKOUT, RiskParams(), BT)
    costly = run_backtest(scenario(spread_bps=10.0, slippage_bps=5.0), BREAKOUT, RiskParams(), BT)
    assert free.trades["costs"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert costly.trades["costs"].iloc[0] > 0
    assert costly.trades["net_pnl"].iloc[0] < free.trades["net_pnl"].iloc[0]
    assert costly.equity.iloc[-1] < free.equity.iloc[-1]


def test_heat_cap_limits_simultaneous_entries():
    params = dict(risk_per_trade=0.005, target_vol=None)
    capped = run_backtest(
        scenario(n_instruments=5),
        BREAKOUT,
        RiskParams(max_portfolio_heat=0.01, **params),
        BT,
    )
    uncapped = run_backtest(
        scenario(n_instruments=5),
        BREAKOUT,
        RiskParams(max_portfolio_heat=None, **params),
        BT,
    )
    # без ограничения открываются все пять; с ограничением 1% — меньше
    assert uncapped.n_positions.max() == 5
    assert 0 < capped.n_positions.max() < 5
    # на входе риск ни одной сделки не превышает лимит суммарного риска
    assert (capped.trades["risk_dollars"] <= 0.01 * capped.trades["entry_equity"] + 1e-6).all()


def test_heat_measures_risk_to_stop_and_caps_position_size():
    """heat — риск до стопа, а не входной 1R, поэтому лимит heat режет размер.

    Стоп 8 ATR при риск-единице 2 ATR: до стопа вчетверо дальше, чем 1R,
    значит одна позиция с риском 1% на входе занимает ~4% heat.
    """
    wide = replace(BREAKOUT, stop_atr=8.0)
    uncapped = run_backtest(
        scenario(n_instruments=3),
        wide,
        RiskParams(risk_per_trade=0.01, max_portfolio_heat=None, target_vol=None),
        BT,
    )
    capped = run_backtest(
        scenario(n_instruments=3),
        wide,
        RiskParams(risk_per_trade=0.01, max_portfolio_heat=0.04, target_vol=None),
        BT,
    )
    assert uncapped.n_positions.max() == 3
    assert uncapped.heat.max() > 0.09  # три позиции по ~4% — больше любого входного 1R
    assert capped.n_positions.max() == 1
    assert capped.heat.max() <= 0.04 + 1e-9  # лимит соблюдается в каждый момент


def test_max_positions_limit():
    result = run_backtest(
        scenario(n_instruments=5),
        BREAKOUT,
        RiskParams(max_positions=1, max_portfolio_heat=None, target_vol=None),
        BT,
    )
    assert len(result.trades) == 1
    assert result.n_positions.max() == 1


def test_leverage_cap_limits_notional():
    capped = run_backtest(
        scenario(),
        BREAKOUT,
        RiskParams(risk_per_trade=0.02, max_gross_leverage=0.5, target_vol=None),
        BT,
    )
    trade = capped.trades.iloc[0]
    notional = trade["units"] * trade["entry_price"]
    assert notional <= 0.5 * 100_000 * (1 + 1e-9)
    assert trade["risk_dollars"] < 0.02 * 100_000  # риск урезан лимитом плеча


def test_vol_target_reduces_exposure():
    data = synthetic_market_data(n_days=700, n_instruments=5, seed=5)
    uncapped = run_backtest(data, StrategyParams(), RiskParams(target_vol=None))
    capped = run_backtest(data, StrategyParams(), RiskParams(target_vol=0.02))
    assert capped.gross_leverage.max() < uncapped.gross_leverage.max()
    assert capped.gross_leverage.max() < 1.0


def test_flat_market_produces_no_trades():
    idx = pd.bdate_range("2020-01-01", periods=400)
    close = pd.DataFrame({"A": np.full(400, 100.0), "B": np.full(400, 50.0)}, index=idx)
    data = MarketData.from_close(close, {"A": Instrument("A"), "B": Instrument("B")})
    result = run_backtest(data)
    assert result.trades.empty
    assert result.equity.iloc[-1] == pytest.approx(100_000.0)
    assert (result.n_positions == 0).all()


def test_no_lookahead_truncation_invariance():
    data = synthetic_market_data(n_days=900, n_instruments=4, seed=9)
    full = run_backtest(data)
    cut = 600
    part = run_backtest(data.iloc(0, cut))

    pd.testing.assert_series_equal(full.equity.iloc[: len(part.equity)], part.equity, check_names=False)
    pd.testing.assert_frame_equal(
        full.positions.iloc[: len(part.positions)], part.positions, check_names=False
    )
    closed = full.trades[full.trades["exit_date"] < data.close.index[cut]]
    pd.testing.assert_frame_equal(closed.reset_index(drop=True), part.trades.reset_index(drop=True))


def test_cash_accounting_identity():
    data = synthetic_market_data(n_days=900, n_instruments=4, seed=4)
    result = run_backtest(data)
    assert result.cash.iloc[-1] == pytest.approx(100_000 + result.trades["net_pnl"].sum(), rel=1e-9)
    identity = result.trades["gross_pnl"] - result.trades["costs"] - result.trades["net_pnl"]
    assert identity.abs().max() < 1e-6
    assert (result.trades["costs"] >= 0).all()
    assert (result.trades["r_multiple"].dropna() != 0).all()


def test_drawdown_stop_flattens_and_halts_trading():
    data = synthetic_market_data(n_days=1200, n_instruments=4, seed=6)
    result = run_backtest(
        data,
        StrategyParams(signal="tsmom", stop_atr=4.0),
        RiskParams(max_drawdown_stop=0.02, daily_loss_limit=None, target_vol=None),
    )
    events = result.events[result.events["type"] == "max_drawdown_stop"]
    assert len(events) == 1
    assert result.stopped_date == events["date"].iloc[0]
    after = result.n_positions.loc[result.stopped_date :]
    assert after.iloc[1:].eq(0).all()  # после остановки позиций нет
    assert result.equity.iloc[-1] > 0


def test_daily_loss_limit_pauses_entries():
    data = synthetic_market_data(n_days=1200, n_instruments=4, seed=6)
    result = run_backtest(
        data,
        StrategyParams(),
        RiskParams(daily_loss_limit=0.001, pause_days=5, target_vol=None),
    )
    events = result.events[result.events["type"] == "daily_loss_limit"]
    assert not events.empty
    for date in events["date"]:
        window = result.n_positions.loc[date : date + pd.Timedelta(days=15)]
        assert window.iloc[1:6].eq(0).all()  # следующие 5 баров — без позиций


def test_martingale_schedule_doubles_after_losses():
    schedule = MartingaleRisk(base_fraction=0.01, multiplier=2.0, max_fraction=0.08)
    assert schedule.next_fraction() == 0.01
    schedule.record(-100.0, -1.0)
    assert schedule.next_fraction() == 0.02
    schedule.record(-200.0, -1.0)
    assert schedule.next_fraction() == 0.04
    schedule.record(-400.0, -1.0)
    assert schedule.next_fraction() == 0.08
    schedule.record(-800.0, -1.0)
    assert schedule.next_fraction() == 0.08  # потолок
    schedule.record(500.0, 0.6)
    assert schedule.next_fraction() == 0.01


def test_martingale_takes_more_risk_than_fixed():
    data = synthetic_market_data(n_days=1500, n_instruments=5, seed=11)
    fixed = run_backtest(data, StrategyParams(), RiskParams())
    aggressive = RiskParams(
        risk_per_trade=0.01,
        max_portfolio_heat=None,
        target_vol=None,
        max_gross_leverage=50.0,
        daily_loss_limit=None,
        max_drawdown_stop=None,
    )
    martingale = run_backtest(data, StrategyParams(), aggressive, schedule=MartingaleRisk(0.01, 2.0, 0.5))
    assert martingale.gross_leverage.max() > fixed.gross_leverage.max()
    fixed_dd = max_drawdown_info(fixed.equity)["depth"]
    martingale_dd = max_drawdown_info(martingale.equity)["depth"]
    assert martingale_dd <= fixed_dd  # просадка глубже (значения отрицательные)


def test_too_few_bars_raises():
    data = synthetic_market_data(n_days=2, n_instruments=1, seed=1)
    with pytest.raises(ValueError, match="not enough bars"):
        run_backtest(data)


def test_risk_unit_defaults_to_stop_distance():
    """1R должен совпадать со стопом: тогда при стопе теряется ровно риск на сделку."""
    narrow = replace(BREAKOUT, stop_atr=2.0, risk_atr=None)
    assert narrow.risk_unit_atr() == 2.0
    # явное значение остаётся для сравнений и старых отчётов
    assert replace(BREAKOUT, risk_atr=3.0, stop_atr=8.0).risk_unit_atr() == 3.0
    # без стопа риск-единица — отдельное число ATR, иначе размер не определить
    assert replace(BREAKOUT, stop_atr=None, risk_atr=None).risk_unit_atr() == 3.0


def test_full_stop_loses_about_one_risk_unit():
    """1R = стоп: капитал на входе под риском ровно risk_per_trade, а стоп даёт −1R."""
    result = run_backtest(scenario(), BREAKOUT, RiskParams(target_vol=None), BT)
    trade = result.trades.iloc[0]
    # размер округляется вниз до шага лота, поэтому чуть меньше 1%
    assert trade["risk_dollars"] == pytest.approx(0.01 * trade["entry_equity"], rel=2e-3)
    assert trade["r_multiple"] >= -1.0 - 1e-9

    # при стопе 8 ATR и той же риск-доле размер позиции вчетверо меньше,
    # но потеря при стопе по-прежнему около 1% капитала, а не 2.7%
    wide = replace(BREAKOUT, stop_atr=8.0, risk_atr=None)
    wide_result = run_backtest(scenario(), wide, RiskParams(target_vol=None), BT)
    assert len(wide_result.trades) == 0  # стоп не тронут: сценарий кончается раньше
    # деньги под риском до стопа остаются ~1% капитала, хотя стоп вчетверо шире
    open_risk = wide_result.heat.iloc[-1] * wide_result.equity.iloc[-1]
    assert open_risk < 0.011 * wide_result.equity.iloc[-1]


def test_swap_is_charged_per_year_not_per_day():
    """Надбавка брокера списывается как годовая ставка, а не дневная."""
    instrument = Instrument(
        symbol="SYN0", point_value=1.0, contract_size=1.0, lot_step=1.0,
        spread_bps=0.0, slippage_bps=0.0, carry_long=0.0, carry_short=0.0,
    )
    data = scenario()
    # одна и та же сцена, но инструмент платит 10% годовых за удержание
    paying = {**data.instruments, "SYN0": replace(instrument, carry_long=-0.10, carry_short=-0.10)}
    data_pay = MarketData.from_frames(
        {"SYN0": pd.DataFrame({"open": data.open["SYN0"], "high": data.high["SYN0"],
                               "low": data.low["SYN0"], "close": data.close["SYN0"]})},
        paying,
    )
    risk = RiskParams(target_vol=None, daily_loss_limit=None)
    charged = run_backtest(data_pay, replace(BREAKOUT, stop_atr=2.0), risk, BT)
    carry = charged.trades["carry"].sum()
    # сделка держится 1 бар: |carry| не больше номинала * 10% / 252
    notional = charged.trades.iloc[0]["units"] * charged.trades.iloc[0]["entry_price"]
    assert abs(carry) <= notional * 0.10 / 252 * 3


def test_costs_include_both_commissions_and_carry():
    """costs — это вся разница между движением цены и деньгами на счёте."""
    costly = scenario(spread_bps=0.0, slippage_bps=0.0)
    result = run_backtest(costly, BREAKOUT, RiskParams(target_vol=None), BT)
    trade = result.trades.iloc[0]
    assert trade["costs"] == pytest.approx(trade["gross_pnl"] - trade["net_pnl"], rel=1e-12)


def test_correlated_heat_counts_common_factor():
    """Коррелированные позиции дают больший риск, чем сумма тех же рисков порознь."""
    idx = pd.bdate_range("2021-01-04", periods=120)
    common = np.sin(np.arange(120) / 3.0) * 0.01          # общий фактор
    frames, instruments = {}, {}
    for k in range(4):
        noise = np.random.default_rng(k).normal(0, 0.001, 120)
        path = 100 * np.exp(np.cumsum(common + noise))
        frames[f"SYN{k}"] = pd.DataFrame(
            {"open": path, "high": path * 1.002, "low": path * 0.998, "close": path}, index=idx
        )
        instruments[f"SYN{k}"] = Instrument(
            symbol=f"SYN{k}", point_value=1.0, contract_size=1.0, lot_step=1.0,
            spread_bps=0.0, slippage_bps=0.0,
        )
    data = MarketData.from_frames(frames, instruments)
    result = run_backtest(
        data,
        StrategyParams(signal="tsmom", lookbacks=(20,), stop_atr=4.0),
        RiskParams(target_vol=None, max_portfolio_heat=None, max_correlated_heat=None, daily_loss_limit=None),
    )
    assert result.n_positions.max() >= 2
    # позиции почти всегда одного знака: корреляционный риск близок к сумме
    mask = result.n_positions >= 2
    assert result.heat_correlated[mask].max() > 0.9 * result.heat[mask].max()


def test_dollar_net_cap_limits_one_way_bets():
    """Лимит нетто-экспозиции не даёт всем сделкам стать одной ставкой на доллар."""
    idx = pd.bdate_range("2021-01-04", periods=160)
    frames, instruments = {}, {}
    trend = 100 * np.exp(0.003 * np.arange(160))  # все валюты растут к доллару одинаково
    for k in range(6):
        path = trend * (1 + 0.002 * k)
        frames[f"FX{k}USD"] = pd.DataFrame(
            {"open": path, "high": path * 1.001, "low": path * 0.999, "close": path}, index=idx
        )
        instruments[f"FX{k}USD"] = Instrument(
            symbol=f"FX{k}USD", point_value=1.0, contract_size=1.0, lot_step=1.0,
            spread_bps=0.0, slippage_bps=0.0,
        )
    data = MarketData.from_frames(frames, instruments)
    strategy = StrategyParams(signal="tsmom", lookbacks=(20,), stop_atr=6.0)
    free = run_backtest(
        data, strategy, RiskParams(target_vol=None, max_dollar_net=None, daily_loss_limit=None)
    )
    capped = run_backtest(
        data, strategy, RiskParams(target_vol=None, max_dollar_net=2, daily_loss_limit=None)
    )
    assert free.dollar_net.max() > 2
    assert capped.dollar_net.max() <= 2


def _one_instrument(carry_long=0.0, carry_short=0.0, close_only=False, drop_at=62):
    """Сцена как в scenario(), но с заданным свопом и режимом данных."""
    data = scenario()
    inst = replace(data.instruments["SYN0"], carry_long=carry_long, carry_short=carry_short)
    frame = pd.DataFrame(
        {"open": data.open["SYN0"], "high": data.high["SYN0"],
         "low": data.low["SYN0"], "close": data.close["SYN0"]}
    )
    if close_only:
        return MarketData.from_close(frame[["close"]].rename(columns={"close": "SYN0"}), {"SYN0": inst})
    return MarketData.from_frames({"SYN0": frame}, {"SYN0": inst})


def test_short_position_pays_negative_swap_instead_of_earning_it():
    """Шорт с отрицательным carry_short должен терять на свопе, а не получать его.

    Раньше размер позиции умножался на знак стороны, а carry уже несёт знак
    платежа: минус на минус давал доход там, где должен быть расход.
    """
    # carry_short = -6% годовых: за шорт платим
    paying = _one_instrument(carry_long=0.06, carry_short=-0.06)
    free = _one_instrument(carry_long=0.0, carry_short=0.0)
    short_bias = replace(BREAKOUT, lookbacks=(20,))

    paid = run_backtest(paying, short_bias, RiskParams(target_vol=None, swap_penalty=0.0), BacktestParams(warmup=40, execution_delay=1))
    zero = run_backtest(free, short_bias, RiskParams(target_vol=None, swap_penalty=0.0), BacktestParams(warmup=40, execution_delay=1))
    assert len(paid.trades) == len(zero.trades) == 1

    # в этом сценарии открывается лонг — он получает ставку
    assert paid.trades["carry"].iloc[0] > 0

    # а теперь принудительно шортовый сценарий: цена падает
    data = scenario()
    close = data.close["SYN0"].copy()
    open_ = data.open["SYN0"].copy()
    high = data.high["SYN0"].copy()
    low = data.low["SYN0"].copy()
    close.iloc[60], open_.iloc[60], high.iloc[60], low.iloc[60] = 97.0, 98.0, 98.5, 96.5
    open_.iloc[61], high.iloc[61], low.iloc[61], close.iloc[61] = 97.0, 97.5, 96.0, 96.5
    open_.iloc[62], high.iloc[62], low.iloc[62], close.iloc[62] = 96.5, 101.0, 96.4, 100.0
    down = MarketData.from_frames(
        {"SYN0": pd.DataFrame({"open": open_, "high": high, "low": low, "close": close})},
        {"SYN0": replace(data.instruments["SYN0"], carry_long=0.06, carry_short=-0.06)},
    )
    result = run_backtest(down, short_bias, RiskParams(target_vol=None, swap_penalty=0.0), BacktestParams(warmup=40, execution_delay=1))
    assert len(result.trades) == 1 and result.trades["side"].iloc[0] == -1
    assert result.trades["carry"].iloc[0] < 0  # шорт платит своп


def _rising_market(real_low: bool = False) -> tuple[pd.DataFrame, dict]:
    """Монотонный рост с резким скачком вверх на баре 80.

    Скачок делает синтетическую свечу широкой: у данных закрытий low окажется
    заметно ниже цены, хотя никакого падения не было. real_low=True задаёт
    такой же провал в настоящем low — на нём стоп обязан сработать.
    """
    n = 90
    idx = pd.bdate_range("2021-01-04", periods=n)
    close = pd.Series(np.linspace(100.0, 118.0, n), index=idx)
    close.iloc[80] += 2.0
    frame = pd.DataFrame({"open": close, "high": close, "low": close, "close": close})
    instruments = {"SYN0": Instrument(
        symbol="SYN0", point_value=1.0, contract_size=1.0, lot_step=1.0,
        spread_bps=0.0, slippage_bps=0.0, intraday_range_ratio=3.0,
    )}
    if real_low:
        frame.iloc[80, frame.columns.get_loc("low")] = close.iloc[80] - 3.0
    return frame, instruments


def test_close_only_ignores_synthetic_high_low_for_stops():
    """В close-only режиме стоп не срабатывает на синтетическом low.

    У данных ФРС high/low синтезированы из размаха закрытий, поэтому «стоп
    внутри бара» — цена, которой на рынке не было. На настоящем OHLC тот же
    провал обязан выбить стоп: иначе тест ничего не доказывает.
    """
    strategy = StrategyParams(signal="breakout", lookbacks=(20,), risk_atr=2.0, stop_atr=3.0)
    params = BacktestParams(warmup=40, execution_delay=1)

    frame, instruments = _rising_market()
    close_only = MarketData.from_close(frame[["close"]].rename(columns={"close": "SYN0"}), instruments)
    stop_level = float(close_only.close["SYN0"].iloc[80]) - 1.0  # заведомо ниже трейлинг-стопа
    assert float(close_only.low["SYN0"].iloc[80]) < stop_level  # синтетический провал есть
    safe = run_backtest(close_only, strategy, RiskParams(target_vol=None), params)
    assert len(safe.trades) == 0            # синтетический low стоп не тронул
    assert safe.n_positions.iloc[-1] == 1   # позиция жива

    # тот же бар с реальным OHLC: low действительно провалился — стоп срабатывает
    ohlc_frame, _ = _rising_market(real_low=True)
    ohlc = MarketData.from_frames({"SYN0": ohlc_frame}, instruments)
    hit = run_backtest(ohlc, strategy, RiskParams(target_vol=None), params)
    assert len(hit.trades) == 1
    assert hit.trades["reason"].iloc[0] == "stop"

    # стоп по цене закрытия тоже работает: закрытие ниже стопа
    drop = close_only.close.copy()
    drop.iloc[80] = 100.0
    falling = MarketData.from_close(drop, instruments)
    closed = run_backtest(falling, strategy, RiskParams(target_vol=None), params)
    first = closed.trades.iloc[0]
    assert first["reason"] == "stop_close_only"
    # исполнение по наблюдённому закрытию (100.0), а не по несуществующей цене внутри бара
    assert float(first["exit_price"]) == pytest.approx(100.0, rel=1e-6)


def test_daily_loss_limit_counts_losses_already_closed():
    """Дневной лимит срабатывает, даже если к закрытию бара позиций не осталось."""
    tight = RiskParams(risk_per_trade=0.01, target_vol=None, daily_loss_limit=0.001, pause_days=2)
    result = run_backtest(scenario(), BREAKOUT, tight, BT)
    kinds = list(result.events["type"])
    assert "daily_loss_limit" in kinds, kinds
    # позиция закрыта на том же баре стопом — и всё равно лимит сработал
    assert result.n_positions.iloc[-1] == 0


def test_heat_excludes_positions_without_stop_but_estimates_them():
    """heat — только риск до жёсткого стопа; позиции без стопа идут в estimated_heat."""
    without_stop = replace(BREAKOUT, stop_atr=None)
    result = run_backtest(scenario(), without_stop, RiskParams(target_vol=None), BT)
    assert result.heat.max() == pytest.approx(0.0)
    assert result.estimated_heat.max() > 0.0

    with_stop = run_backtest(scenario(), BREAKOUT, RiskParams(target_vol=None), BT)
    assert with_stop.heat.max() > 0.0
    assert with_stop.estimated_heat.max() == pytest.approx(0.0)


def test_heat_cap_still_counts_positions_without_stop():
    """Позиции без стопа не видны в heat, но лимит heat обязан их учитывать.

    Иначе при stop_atr=None лимит молча перестал бы работать: «риск до стопа»
    для таких позиций не существует, и в лимит попал бы ноль.
    """
    without_stop = replace(BREAKOUT, stop_atr=None)
    uncapped = run_backtest(
        scenario(n_instruments=4), without_stop,
        RiskParams(risk_per_trade=0.01, max_portfolio_heat=None, target_vol=None), BT,
    )
    capped = run_backtest(
        scenario(n_instruments=4), without_stop,
        RiskParams(risk_per_trade=0.01, max_portfolio_heat=0.012, target_vol=None), BT,
    )
    assert uncapped.n_positions.max() == 4
    assert uncapped.heat.max() == pytest.approx(0.0)          # риск до стопа не считается
    assert uncapped.estimated_heat.max() > 0.03               # но он оценён
    assert capped.n_positions.max() < uncapped.n_positions.max()
