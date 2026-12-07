//+------------------------------------------------------------------+
//|                                   CentPulse_Breakout.mq5         |
//|              Impulse / session-open breakout for cent accounts   |
//|                                                                  |
//|  Счёт 4 портфеля (Stage 2, MT5): импульс на открытии Лондона.    |
//|  ATR-расширение + пробой канала, трейлинг, тайм-стоп. Работает  |
//|  на Hedging и Netting (одна позиция). Filling — автоматически.   |
//|                                                                  |
//|  Инструменты: GBPJPY, XAUUSD (M15).                              |
//|  ВНИМАНИЕ по XAUUSD: на мин. лоте 0.01 стоп 200 пунктов = 200    |
//|  центов убытка. Для золота используйте UseRiskLot=true и узкий   |
//|  SL (см. пресет XAUUSD_Pulse.set), либо больший RiskPercent.     |
//+------------------------------------------------------------------+
#property strict
#property version   "2.00"
#property description "MT5 impulse breakout EA with ATR filter and risk lot"

#include <Trade\Trade.mqh>
CTrade trade;

//--- Входные параметры
input double   StartLot            = 0.10;   // Лот (если UseRiskLot=false)
input bool     UseRiskLot          = false;  // Лот по риску через OrderCalcProfit
input double   RiskPercent         = 2.0;    // Риск на сделку, % от баланса
input int      ATRPeriod           = 14;     // Период ATR
input double   ATRMultiplier       = 1.50;   // Порог расширения волатильности
input int      BreakoutBars        = 10;     // Баров канала пробоя
input int      StartHour           = 8;      // Начало сессии (серверное время)
input int      EndHour             = 11;     // Конец сессии
input int      StopLossPoints      = 150;    // Стоп-лосс в пунктах
input int      TrailingStop        = 100;    // Трейлинг-стоп в пунктах
input int      MaxHoldingMinutes   = 90;     // Тайм-стоп
input double   TargetMultiplier    = 3.0;    // Цель разгона (x3)
input double   MaxDrawdownPercent  = 30.0;   // Аварийный выход, %
input int      MaxSpreadPoints     = 30;     // Макс. спред
input int      SlippagePoints      = 30;     // Допустимый сдвиг цены
input bool     UseEquityTarget     = true;   // Авто-выход по цели
input int      MagicNumber         = 77704;  // Magic number

double InitialBalance = 0;
bool   TargetReached  = false;
bool   StoppedByDrawdown = false;
int    hATR = INVALID_HANDLE;

//+------------------------------------------------------------------+
int OnInit()
{
   trade.SetExpertMagicNumber(MagicNumber);
   trade.SetDeviationInPoints(SlippagePoints);
   trade.SetTypeFillingBySymbol(_Symbol);

   hATR = iATR(_Symbol, PERIOD_CURRENT, ATRPeriod);
   if(hATR == INVALID_HANDLE)
   {
      Print("Ошибка создания ATR: ", GetLastError());
      return(INIT_FAILED);
   }

   InitialBalance = LoadInitialBalance();
   if(InitialBalance <= 0)
   {
      InitialBalance = AccountInfoDouble(ACCOUNT_BALANCE);
      SaveInitialBalance(InitialBalance);
   }
   Print("CentPulse_Breakout (MT5) запущен. Symbol=", _Symbol,
         " Session=", StartHour, "-", EndHour,
         " InitialBalance=", DoubleToString(InitialBalance, 2));
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   if(hATR != INVALID_HANDLE) IndicatorRelease(hATR);
   Print("CentPulse_Breakout остановлен. Reason=", reason);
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
      Alert("CentPulse: цель разгона достигнута на ", _Symbol);
      return;
   }

   if(MaxDrawdownPercent > 0 &&
      AccountInfoDouble(ACCOUNT_EQUITY) <= InitialBalance * (1.0 - MaxDrawdownPercent / 100.0))
   {
      CloseAll();
      StoppedByDrawdown = true;
      Print("АВАРИЙНЫЙ ВЫХОД по просадке. Эквити=", DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2));
      Alert("CentPulse: аварийный выход по просадке на ", _Symbol);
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
   double atr[];
   if(CopyBuffer(hATR, 0, 0, 2, atr) < 2) return;
   if(atr[1] <= 0) return;
   if(atr[0] < atr[1] * ATRMultiplier) return; // нет импульса

   int hiIdx = iHighest(_Symbol, PERIOD_CURRENT, MODE_HIGH, BreakoutBars, 1);
   int loIdx = iLowest(_Symbol, PERIOD_CURRENT, MODE_LOW, BreakoutBars, 1);
   if(hiIdx < 0 || loIdx < 0) return;

   double highLevel = iHigh(_Symbol, PERIOD_CURRENT, hiIdx);
   double lowLevel  = iLow(_Symbol, PERIOD_CURRENT, loIdx);
   double point     = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   int    digits    = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);

   if(tick.ask > highLevel)
   {
      double sl = NormalizeDouble(tick.ask - StopLossPoints * point, digits);
      double lot = UseRiskLot ? CalcLotByRisk(ORDER_TYPE_BUY, tick.ask, sl)
                              : NormalizeLot(StartLot);
      if(lot <= 0) return;
      if(!trade.Buy(lot, _Symbol, tick.ask, sl, 0, "Pulse_Buy"))
         Print("Pulse Buy ошибка: ", trade.ResultRetcodeDescription());
   }
   else if(tick.bid < lowLevel)
   {
      double sl = NormalizeDouble(tick.bid + StopLossPoints * point, digits);
      double lot = UseRiskLot ? CalcLotByRisk(ORDER_TYPE_SELL, tick.bid, sl)
                              : NormalizeLot(StartLot);
      if(lot <= 0) return;
      if(!trade.Sell(lot, _Symbol, tick.bid, sl, 0, "Pulse_Sell"))
         Print("Pulse Sell ошибка: ", trade.ResultRetcodeDescription());
   }
}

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

      long   type  = PositionGetInteger(POSITION_TYPE);
      double open  = PositionGetDouble(POSITION_PRICE_OPEN);
      double curSL = PositionGetDouble(POSITION_SL);

      if(type == POSITION_TYPE_BUY && tick.bid - open > TrailingStop * point)
      {
         double newSL = NormalizeDouble(tick.bid - TrailingStop * point, digits);
         if(curSL < newSL || curSL == 0)
            if(!trade.PositionModify(posTicket, newSL, 0))
               Print("Modify Buy ошибка: ", trade.ResultRetcodeDescription());
      }
      else if(type == POSITION_TYPE_SELL && open - tick.ask > TrailingStop * point)
      {
         double newSL = NormalizeDouble(tick.ask + TrailingStop * point, digits);
         if(curSL > newSL || curSL == 0)
            if(!trade.PositionModify(posTicket, newSL, 0))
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
   return "CentPulse_Bal_" + IntegerToString(AccountInfoInteger(ACCOUNT_LOGIN)) + "_" +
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
