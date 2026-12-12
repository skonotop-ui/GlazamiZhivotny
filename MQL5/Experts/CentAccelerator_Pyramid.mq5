//+------------------------------------------------------------------+
//|                                     CentAccelerator_Pyramid.mq5  |
//|                        Aggressive Trend Pyramiding for Cent Accs |
//|                                                                  |
//|  Счёт 1 портфеля (Stage 2, MT5): трендовый пирамидинг на пробоях.|
//|  Требуется режим HEDGING (на NETTING EA не запустится — позиции  |
//|  сливались бы в одну). Filling mode подбирается автоматически   |
//|  через trade.SetTypeFillingBySymbol().                           |
//|                                                                  |
//|  Инструменты: XAUUSD, GBPJPY (M15-H1).                           |
//+------------------------------------------------------------------+
#property strict
#property version   "2.00"
#property description "MT5 trend pyramiding EA (Hedging only) with equity-target exit"

#include <Trade\Trade.mqh>
CTrade trade;

//--- Входные параметры
input double   StartLot            = 0.10;   // Начальный лот (на 1000-2000 центов)
input double   LotMultiplier       = 1.30;   // Множитель доливки по тренду
input int      StepPoints          = 150;    // Шаг доливки в пунктах
input int      TrailingStop        = 120;    // Трейлинг-стоп в пунктах
input int      TrailingStepPoints  = 20;     // M-17: мин. шаг улучшения SL, pts (0 = без гистерезиса)
input int      InitialStopLossPoints= 150;   // Начальный SL в пунктах (P-01)
input int      BreakoutPeriod      = 20;     // Период канала пробоя (Дончиан)
input double   TargetMultiplier    = 3.0;    // Цель разгона (3.0 = x3)
input double   MaxDrawdownPercent  = 40.0;   // Аварийный выход при просадке, %
input int      MaxOrders           = 8;      // Макс. число позиций в пирамиде
input int      MaxSpreadPoints     = 30;     // Макс. спред в пунктах
input int      SlippagePoints      = 30;     // Допустимый сдвиг цены
input bool     UseEquityTarget     = true;   // Включить авто-выход по цели
input int      MagicNumber         = 77701;  // Magic number

double InitialBalance = 0;
bool   TargetReached  = false;
bool   StoppedByDrawdown = false;

//+------------------------------------------------------------------+
//| M-13: валидация входов до любой торговой активности.            |
//| Неверное значение не должно давать «запустился и молчит»:      |
//| такой запуск отвергается с указанием конкретного параметра.     |
//+------------------------------------------------------------------+
bool InputsValid()
{
   if(StartLot <= 0.0)
      { Print("INIT FAILED: StartLot <= 0");                return false; }
   if(LotMultiplier < 1.0)
      { Print("INIT FAILED: LotMultiplier < 1.0");          return false; }
   if(StepPoints <= 0)
      { Print("INIT FAILED: StepPoints <= 0");              return false; }
   if(TrailingStop <= 0)
      { Print("INIT FAILED: TrailingStop <= 0");            return false; }
   if(TrailingStepPoints < 0)
      { Print("INIT FAILED: TrailingStepPoints < 0");       return false; }
   if(InitialStopLossPoints <= 0)
      { Print("INIT FAILED: InitialStopLossPoints <= 0");   return false; }
   if(BreakoutPeriod < 2)
      { Print("INIT FAILED: BreakoutPeriod < 2");           return false; }
   if(TargetMultiplier <= 1.0)
      { Print("INIT FAILED: TargetMultiplier <= 1.0");      return false; }
   if(MaxDrawdownPercent < 0.0 || MaxDrawdownPercent >= 100.0)
      { Print("INIT FAILED: MaxDrawdownPercent вне 0..100"); return false; }
   if(MaxOrders < 1)
      { Print("INIT FAILED: MaxOrders < 1");                return false; }
   if(MaxSpreadPoints < 0)
      { Print("INIT FAILED: MaxSpreadPoints < 0");          return false; }
   if(SlippagePoints < 0)
      { Print("INIT FAILED: SlippagePoints < 0");           return false; }
   if(MagicNumber < 0)
      { Print("INIT FAILED: MagicNumber < 0");              return false; }
   return true;
}

//+------------------------------------------------------------------+
int OnInit()
{
   if(!InputsValid())
      return(INIT_PARAMETERS_INCORRECT);

   // Hedging обязателен: на NETTING доливки сливались бы в одну позицию
   long mode = AccountInfoInteger(ACCOUNT_MARGIN_MODE);
   if(mode != ACCOUNT_MARGIN_MODE_RETAIL_HEDGING)
   {
      Print("ОШИБКА: CentAccelerator_Pyramid требует режим HEDGING. ",
            "Счёт открыт в NETTING — пирамидинг невозможен. Откройте Hedging-счёт.");
      return(INIT_FAILED);
   }

   trade.SetExpertMagicNumber(MagicNumber);
   trade.SetDeviationInPoints(SlippagePoints);
   trade.SetTypeFillingBySymbol(_Symbol); // FOK/IOC — как у брокера

   InitialBalance = LoadInitialBalance();
   if(InitialBalance <= 0)
   {
      InitialBalance = AccountInfoDouble(ACCOUNT_BALANCE);
      if(InitialBalance <= 0)
      {
         Print("INIT FAILED: баланс счёта не положительный (", InitialBalance, ")");
         return(INIT_FAILED);
      }
      SaveInitialBalance(InitialBalance);
   }
   Print("CentAccelerator_Pyramid (MT5) запущен. Symbol=", _Symbol,
         " InitialBalance=", DoubleToString(InitialBalance, 2),
         " TargetEquity=", DoubleToString(InitialBalance * TargetMultiplier, 2));
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   Print("CentAccelerator_Pyramid остановлен. Reason=", reason);
}

//+------------------------------------------------------------------+
void OnTick()
{
   if(TargetReached || StoppedByDrawdown) return;

   MqlTick tick;
   if(!SymbolInfoTick(_Symbol, tick)) return;

   // 1. Цель разгона
   if(UseEquityTarget && AccountInfoDouble(ACCOUNT_EQUITY) >= InitialBalance * TargetMultiplier)
   {
      // P-02: флаг ставится только после фактического закрытия всех позиций.
      CloseAllPositions();
      if(CountPositions() == 0)
      {
         TargetReached = true;
         Print("ЦЕЛЬ РАЗГОНА ДОСТИГНУТА! Эквити=", DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2));
         Alert("CentAccelerator: цель разгона достигнута на ", _Symbol);
      }
      else
         Print("Закрытие не завершено, осталось позиций: ", CountPositions());
      return;
   }

   // 2. Аварийный выход
   if(MaxDrawdownPercent > 0 &&
      AccountInfoDouble(ACCOUNT_EQUITY) <= InitialBalance * (1.0 - MaxDrawdownPercent / 100.0))
   {
      // P-02: флаг ставится только после фактического закрытия всех позиций.
      CloseAllPositions();
      if(CountPositions() == 0)
      {
         StoppedByDrawdown = true;
         Print("АВАРИЙНЫЙ ВЫХОД по просадке. Эквити=", DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2));
         Alert("CentAccelerator: аварийный выход по просадке на ", _Symbol);
      }
      else
         Print("Аварийное закрытие не завершено, осталось позиций: ", CountPositions());
      return;
   }

   // 3. Трейлинг ведётся всегда и не зависит от спреда (P-04).
   ManageTrailing(tick);

   // 4. Фильтр спреда блокирует только новые входы.
   double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   if(point <= 0) return;
   if((tick.ask - tick.bid) / point > MaxSpreadPoints) return;

   int orders = CountPositions();
   if(orders == 0)
      TryEntry(tick);
   else if(orders < MaxOrders)
      CheckPyramiding(tick);
}

//+------------------------------------------------------------------+
//| P-01: начальный SL. 0.0 = вход запрещён                        |
//| Уровень брокера проверяется до расчёта: SL ближе stop/freeze    |
//| уровня будет отвергнут сервером (10016), поэтому вход не шлётся.|
//+------------------------------------------------------------------+
double InitialStopPrice(const bool isBuy, const double price)
{
   long stopLevel = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL);
   long freeze    = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_FREEZE_LEVEL);
   int  minDistance = (int)MathMax(stopLevel, freeze);

   if(InitialStopLossPoints <= minDistance)
   {
      Print("ВХОД ЗАБЛОКИРОВАН: SL=", InitialStopLossPoints,
            " <= уровня брокера ", minDistance);
      return 0.0;
   }

   double point  = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   int    digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   double sl = isBuy ? price - InitialStopLossPoints * point
                     : price + InitialStopLossPoints * point;

   sl = NormalizeDouble(sl, digits);
   return (sl > 0.0) ? sl : 0.0;
}

//+------------------------------------------------------------------+
void TryEntry(const MqlTick &tick)
{
   int hiIdx = iHighest(_Symbol, PERIOD_CURRENT, MODE_HIGH, BreakoutPeriod, 1);
   int loIdx = iLowest(_Symbol, PERIOD_CURRENT, MODE_LOW, BreakoutPeriod, 1);
   if(hiIdx < 0 || loIdx < 0) return;

   double highLevel = iHigh(_Symbol, PERIOD_CURRENT, hiIdx);
   double lowLevel  = iLow(_Symbol, PERIOD_CURRENT, loIdx);

   double lot = NormalizeLot(StartLot);
   if(lot <= 0) return;

   if(tick.ask > highLevel)
   {
      double sl = InitialStopPrice(true, tick.ask);
      if(sl <= 0.0) return;
      if(!trade.Buy(lot, _Symbol, tick.ask, sl, 0, "Accel_Buy"))
         Print("Buy ошибка: ", trade.ResultRetcodeDescription());
   }
   else if(tick.bid < lowLevel)
   {
      double sl = InitialStopPrice(false, tick.bid);
      if(sl <= 0.0) return;
      if(!trade.Sell(lot, _Symbol, tick.bid, sl, 0, "Accel_Sell"))
         Print("Sell ошибка: ", trade.ResultRetcodeDescription());
   }
}

//+------------------------------------------------------------------+
void CheckPyramiding(const MqlTick &tick)
{
   int      lastType      = -1;
   double   lastOpenPrice = 0;
   double   lastLot       = 0;
   datetime lastOpenTime  = 0;
   int      total         = 0;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong posTicket = PositionGetTicket(i);
      if(posTicket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;
      if(total == 0 || PositionGetInteger(POSITION_TIME) > lastOpenTime)
      {
         lastType       = (int)PositionGetInteger(POSITION_TYPE);
         lastOpenPrice  = PositionGetDouble(POSITION_PRICE_OPEN);
         lastLot        = PositionGetDouble(POSITION_VOLUME);
         lastOpenTime   = (datetime)PositionGetInteger(POSITION_TIME);
      }
      total++;
   }
   if(total == 0 || lastType < 0) return;

   double nextLot = NormalizeLot(lastLot * LotMultiplier);
   if(nextLot <= 0) return;
   double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);

   if(lastType == POSITION_TYPE_BUY && tick.ask >= lastOpenPrice + StepPoints * point)
   {
      double sl = InitialStopPrice(true, tick.ask);
      if(sl <= 0.0) return;
      if(!trade.Buy(nextLot, _Symbol, tick.ask, sl, 0, "Pyramid_Buy"))
         Print("Pyramid Buy ошибка: ", trade.ResultRetcodeDescription());
   }
   else if(lastType == POSITION_TYPE_SELL && tick.bid <= lastOpenPrice - StepPoints * point)
   {
      double sl = InitialStopPrice(false, tick.bid);
      if(sl <= 0.0) return;
      if(!trade.Sell(nextLot, _Symbol, tick.bid, sl, 0, "Pyramid_Sell"))
         Print("Pyramid Sell ошибка: ", trade.ResultRetcodeDescription());
   }
}

//+------------------------------------------------------------------+
void ManageTrailing(const MqlTick &tick)
{
   double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   int    digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
   // M-03: SL ближе уровня брокера отвергается сервером (10016).
   int    minDistance = (int)MathMax(SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL),
                                     SymbolInfoInteger(_Symbol, SYMBOL_TRADE_FREEZE_LEVEL));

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
         double newSL = MathMin(tick.bid - TrailingStop * point, tick.bid - minDistance * point);
         newSL = NormalizeDouble(newSL, digits);
         // M-17: гистерезис. SL двигается только при улучшении более чем на
         // TrailingStepPoints пунктов. TrailingStepPoints=0 = прежнее поведение.
         int gainPts = (int)MathRound((newSL - curSL) / point);
         if(curSL == 0 || gainPts > TrailingStepPoints)
            if(!trade.PositionModify(posTicket, newSL, 0))
               Print("Modify Buy ошибка: ", trade.ResultRetcodeDescription());
      }
      else if(type == POSITION_TYPE_SELL && open - tick.ask > TrailingStop * point)
      {
         double newSL = MathMax(tick.ask + TrailingStop * point, tick.ask + minDistance * point);
         newSL = NormalizeDouble(newSL, digits);
         // M-17: гистерезис (зеркально для SELL), шаг в пунктах.
         int gainPts = (int)MathRound((curSL - newSL) / point);
         if(curSL == 0 || gainPts > TrailingStepPoints)
            if(!trade.PositionModify(posTicket, newSL, 0))
               Print("Modify Sell ошибка: ", trade.ResultRetcodeDescription());
      }
   }
}

//+------------------------------------------------------------------+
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

void CloseAllPositions()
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
   return "CentAccel_Bal_" + IntegerToString(AccountInfoInteger(ACCOUNT_LOGIN)) + "_" +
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
