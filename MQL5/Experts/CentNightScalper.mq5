//+------------------------------------------------------------------+
//|                                   CentNightScalper.mq5           |
//|              Asian-session scalper for cent accounts             |
//|                                                                  |
//|  Счёт 3 портфеля (Stage 2, MT5): азиатская сессия, мини-пробой + |
//|  EMA, короткий SL/TP. Работает и на Hedging, и на Netting        |
//|  (одна позиция за раз). Filling — автоматически по символу.     |
//|                                                                  |
//|  Лот: фиксированный (StartLot) или по риску (UseRiskLot) через   |
//|  OrderCalcProfit — честный расчёт в центах счёта.                |
//|                                                                  |
//|  Инструменты: EURCHF, USDCAD (M15). Не торговать в новости.      |
//+------------------------------------------------------------------+
#property strict
#property version   "2.00"
#property description "MT5 night scalper with risk-based lot (OrderCalcProfit)"

#include <Trade\Trade.mqh>
CTrade trade;

//--- Входные параметры
input double   StartLot            = 0.10;   // Лот (если UseRiskLot=false)
input bool     UseRiskLot          = false;  // Лот по риску через OrderCalcProfit
input double   RiskPercent         = 2.0;    // Риск на сделку, % от баланса
input int      StartHour           = 0;      // Начало сессии (серверное время)
input int      EndHour             = 7;      // Конец сессии (серверное время)
input int      EMAPeriod           = 20;     // Период EMA-фильтра
input int      BreakoutBars        = 5;      // Баров для мини-пробоя
input int      StopLossPoints      = 80;     // Стоп-лосс в пунктах
input int      TakeProfitPoints    = 120;    // Тейк-профит в пунктах
input int      TrailingStopPoints  = 50;     // Трейлинг после +50 пунктов
input int      MaxHoldingMinutes   = 120;    // Макс. время в сделке
input double   TargetMultiplier    = 3.0;    // Цель разгона (x3)
input double   MaxDrawdownPercent  = 30.0;   // Аварийный выход, %
input int      MaxSpreadPoints     = 20;     // Макс. спред
input int      SlippagePoints      = 20;     // Допустимый сдвиг цены
input bool     UseEquityTarget     = true;   // Авто-выход по цели
input int      MagicNumber         = 77703;  // Magic number

double InitialBalance = 0;
bool   TargetReached  = false;
bool   StoppedByDrawdown = false;
int    hEMA = INVALID_HANDLE;

//+------------------------------------------------------------------+
int OnInit()
{
   trade.SetExpertMagicNumber(MagicNumber);
   trade.SetDeviationInPoints(SlippagePoints);
   trade.SetTypeFillingBySymbol(_Symbol);

   hEMA = iMA(_Symbol, PERIOD_CURRENT, EMAPeriod, 0, MODE_EMA, PRICE_CLOSE);
   if(hEMA == INVALID_HANDLE)
   {
      Print("Ошибка создания EMA: ", GetLastError());
      return(INIT_FAILED);
   }

   InitialBalance = LoadInitialBalance();
   if(InitialBalance <= 0)
   {
      InitialBalance = AccountInfoDouble(ACCOUNT_BALANCE);
      SaveInitialBalance(InitialBalance);
   }
   Print("CentNightScalper (MT5) запущен. Symbol=", _Symbol,
         " Session=", StartHour, "-", EndHour,
         " InitialBalance=", DoubleToString(InitialBalance, 2));
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   if(hEMA != INVALID_HANDLE) IndicatorRelease(hEMA);
   Print("CentNightScalper остановлен. Reason=", reason);
}

//+------------------------------------------------------------------+
void OnTick()
{
   if(TargetReached || StoppedByDrawdown) return;

   MqlTick tick;
   if(!SymbolInfoTick(_Symbol, tick)) return;

   if(UseEquityTarget && AccountInfoDouble(ACCOUNT_EQUITY) >= InitialBalance * TargetMultiplier)
   {
      CloseAll();
      TargetReached = true;
      Print("ЦЕЛЬ РАЗГОНА ДОСТИГНУТА! Эквити=", DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2));
      Alert("CentNightScalper: цель разгона достигнута на ", _Symbol);
      return;
   }

   if(MaxDrawdownPercent > 0 &&
      AccountInfoDouble(ACCOUNT_EQUITY) <= InitialBalance * (1.0 - MaxDrawdownPercent / 100.0))
   {
      CloseAll();
      StoppedByDrawdown = true;
      Print("АВАРИЙНЫЙ ВЫХОД по просадке. Эквити=", DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2));
      Alert("CentNightScalper: аварийный выход по просадке на ", _Symbol);
      return;
   }

   double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   if(point <= 0) return;
   if((tick.ask - tick.bid) / point > MaxSpreadPoints) return;

   ManageTrailing(tick);
   ManageTimeStop();

   if(CountPositions() > 0) return;
   if(!InSession()) return;

   TryEntry(tick);
}

bool InSession()
{
   int h = TimeHour(TimeCurrent());
   if(StartHour <= EndHour) return (h >= StartHour && h < EndHour);
   return (h >= StartHour || h < EndHour);
}

//+------------------------------------------------------------------+
void TryEntry(const MqlTick &tick)
{
   int hiIdx = iHighest(_Symbol, PERIOD_CURRENT, MODE_HIGH, BreakoutBars, 1);
   int loIdx = iLowest(_Symbol, PERIOD_CURRENT, MODE_LOW, BreakoutBars, 1);
   if(hiIdx < 0 || loIdx < 0) return;

   double highLevel = iHigh(_Symbol, PERIOD_CURRENT, hiIdx);
   double lowLevel  = iLow(_Symbol, PERIOD_CURRENT, loIdx);

   double ema[];
   if(CopyBuffer(hEMA, 0, 0, 1, ema) < 1) return;

   double point  = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   int    digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);

   if(tick.ask > highLevel && tick.ask > ema[0])
   {
      double sl = NormalizeDouble(tick.ask - StopLossPoints * point, digits);
      double tp = NormalizeDouble(tick.ask + TakeProfitPoints * point, digits);
      double lot = UseRiskLot ? CalcLotByRisk(ORDER_TYPE_BUY, tick.ask, sl)
                              : NormalizeLot(StartLot);
      if(lot <= 0) return;
      if(!trade.Buy(lot, _Symbol, tick.ask, sl, tp, "Night_Buy"))
         Print("Night Buy ошибка: ", trade.ResultRetcodeDescription());
   }
   else if(tick.bid < lowLevel && tick.bid < ema[0])
   {
      double sl = NormalizeDouble(tick.bid + StopLossPoints * point, digits);
      double tp = NormalizeDouble(tick.bid - TakeProfitPoints * point, digits);
      double lot = UseRiskLot ? CalcLotByRisk(ORDER_TYPE_SELL, tick.bid, sl)
                              : NormalizeLot(StartLot);
      if(lot <= 0) return;
      if(!trade.Sell(lot, _Symbol, tick.bid, sl, tp, "Night_Sell"))
         Print("Night Sell ошибка: ", trade.ResultRetcodeDescription());
   }
}

//+------------------------------------------------------------------+
//| Лот по риску: убыток на мин. лоте через OrderCalcProfit          |
//+------------------------------------------------------------------+
double CalcLotByRisk(ENUM_ORDER_TYPE type, double entry, double slPrice)
{
   double minLot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double riskMoney = AccountInfoDouble(ACCOUNT_BALANCE) * RiskPercent / 100.0;
   double profit = 0.0;
   if(!OrderCalcProfit(type, _Symbol, minLot, entry, slPrice, profit)) return minLot;
   double lossPerMinLot = MathAbs(profit);
   if(lossPerMinLot <= 0) return minLot;
   return NormalizeLot(minLot * riskMoney / lossPerMinLot);
}

//+------------------------------------------------------------------+
void ManageTrailing(const MqlTick &tick)
{
   double point  = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   int    digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);

   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong posTicket = PositionGetTicket(i);
      if(posTicket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;

      long   type = PositionGetInteger(POSITION_TYPE);
      double open = PositionGetDouble(POSITION_PRICE_OPEN);
      double curSL = PositionGetDouble(POSITION_SL);
      double curTP = PositionGetDouble(POSITION_TP);

      if(type == POSITION_TYPE_BUY && tick.bid - open > TrailingStopPoints * point)
      {
         double newSL = NormalizeDouble(tick.bid - TrailingStopPoints * point, digits);
         if(curSL < newSL || curSL == 0)
            if(!trade.PositionModify(posTicket, newSL, curTP))
               Print("Modify Buy ошибка: ", trade.ResultRetcodeDescription());
      }
      else if(type == POSITION_TYPE_SELL && open - tick.ask > TrailingStopPoints * point)
      {
         double newSL = NormalizeDouble(tick.ask + TrailingStopPoints * point, digits);
         if(curSL > newSL || curSL == 0)
            if(!trade.PositionModify(posTicket, newSL, curTP))
               Print("Modify Sell ошибка: ", trade.ResultRetcodeDescription());
      }
   }
}

void ManageTimeStop()
{
   if(MaxHoldingMinutes <= 0) return;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong posTicket = PositionGetTicket(i);
      if(posTicket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;
      if(TimeCurrent() - PositionGetInteger(POSITION_TIME) > MaxHoldingMinutes * 60)
         if(!trade.PositionClose(posTicket))
            Print("TimeStop Close ошибка: ", trade.ResultRetcodeDescription());
   }
}

int CountPositions()
{
   int count = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong posTicket = PositionGetTicket(i);
      if(posTicket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) == _Symbol &&
         PositionGetInteger(POSITION_MAGIC) == MagicNumber) count++;
   }
   return count;
}

void CloseAll()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong posTicket = PositionGetTicket(i);
      if(posTicket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;
      if(!trade.PositionClose(posTicket))
         Print("Close ошибка: ", trade.ResultRetcodeDescription());
   }
}

double NormalizeLot(double lot)
{
   double minLot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxLot = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double step   = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(step <= 0) step = 0.01;
   lot = MathFloor(lot / step) * step;
   lot = NormalizeDouble(lot, 2);
   if(lot < minLot) lot = minLot;
   if(lot > maxLot) lot = maxLot;
   return lot;
}

string BalanceKey()
{
   return "CentNight_Bal_" + IntegerToString(AccountInfoInteger(ACCOUNT_LOGIN)) + "_" +
          IntegerToString(MagicNumber);
}

double LoadInitialBalance()
{
   string key = BalanceKey();
   if(GlobalVariableCheck(key)) return GlobalVariableGet(key);
   return 0;
}

void SaveInitialBalance(double bal)
{
   GlobalVariableSet(BalanceKey(), bal);
}
//+------------------------------------------------------------------+
