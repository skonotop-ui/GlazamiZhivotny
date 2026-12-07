//+------------------------------------------------------------------+
//|                                  CentGrid_MeanReversion.mq5      |
//|              Adaptive grid / mean reversion for cent accounts    |
//|                                                                  |
//|  Счёт 2 портфеля (Stage 2, MT5): возврат к среднему на кросс-    |
//|  курсах. Требуется HEDGING (на NETTING корзина слилась бы в одну |
//|  позицию). Filling — автоматически по символу.                  |
//|                                                                  |
//|  Инструменты: AUDCAD, AUDNZD, NZDCAD (H1).                        |
//|  ВНИМАНИЕ: сетка сливает на затяжном тренде — обязателен         |
//|  MaxDrawdownPercent и тест на истории с учётом спреда.           |
//+------------------------------------------------------------------+
#property strict
#property version   "2.00"
#property description "MT5 adaptive mean-reversion grid (Hedging only)"

#include <Trade\Trade.mqh>
CTrade trade;

//--- Входные параметры
input double   StartLot              = 0.10;   // Начальный лот корзины
input double   LotMultiplier         = 1.30;   // Множитель лота при усреднении
input int      MAPeriod              = 50;     // Период средней
input int      DeviationPoints       = 200;    // Отклонение от MA для входа
input int      RSIPeriod             = 14;     // Период RSI
input int      RSI_Oversold          = 30;     // RSI перепроданности (BUY)
input int      RSI_Overbought        = 70;     // RSI перекупленности (SELL)
input int      StepPoints            = 150;    // Базовый шаг усреднения
input double   StepMultiplier        = 1.20;   // Рост шага с каждой позицией
input int      BasketTakeProfitPoints= 80;     // Тейк корзины (взвеш. пункты)
input double   TargetMultiplier      = 3.0;    // Цель разгона (x3)
input double   MaxDrawdownPercent    = 35.0;   // Аварийный выход, %
input int      MaxOrders             = 10;     // Макс. позиций в корзине
input int      MaxSpreadPoints       = 25;     // Макс. спред
input int      SlippagePoints        = 30;     // Допустимый сдвиг цены
input bool     UseEquityTarget       = true;   // Авто-выход по цели
input int      MagicNumber           = 77702;  // Magic number

double InitialBalance = 0;
bool   TargetReached  = false;
bool   StoppedByDrawdown = false;
int    hMA = INVALID_HANDLE;
int    hRSI = INVALID_HANDLE;

//+------------------------------------------------------------------+
int OnInit()
{
   long mode = AccountInfoInteger(ACCOUNT_MARGIN_MODE);
   if(mode != ACCOUNT_MARGIN_MODE_RETAIL_HEDGING)
   {
      Print("ОШИБКА: CentGrid_MeanReversion требует режим HEDGING. ",
            "Счёт открыт в NETTING — корзина невозможна. Откройте Hedging-счёт.");
      return(INIT_FAILED);
   }

   trade.SetExpertMagicNumber(MagicNumber);
   trade.SetDeviationInPoints(SlippagePoints);
   trade.SetTypeFillingBySymbol(_Symbol);

   hMA  = iMA(_Symbol, PERIOD_CURRENT, MAPeriod, 0, MODE_EMA, PRICE_CLOSE);
   hRSI = iRSI(_Symbol, PERIOD_CURRENT, RSIPeriod, PRICE_CLOSE);
   if(hMA == INVALID_HANDLE || hRSI == INVALID_HANDLE)
   {
      Print("Ошибка создания индикаторов MA/RSI: ", GetLastError());
      return(INIT_FAILED);
   }

   InitialBalance = LoadInitialBalance();
   if(InitialBalance <= 0)
   {
      InitialBalance = AccountInfoDouble(ACCOUNT_BALANCE);
      SaveInitialBalance(InitialBalance);
   }
   Print("CentGrid_MeanReversion (MT5) запущен. Symbol=", _Symbol,
         " InitialBalance=", DoubleToString(InitialBalance, 2));
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   if(hMA != INVALID_HANDLE)  IndicatorRelease(hMA);
   if(hRSI != INVALID_HANDLE) IndicatorRelease(hRSI);
   Print("CentGrid_MeanReversion остановлен. Reason=", reason);
}

//+------------------------------------------------------------------+
void OnTick()
{
   if(TargetReached || StoppedByDrawdown) return;

   MqlTick tick;
   if(!SymbolInfoTick(_Symbol, tick)) return;

   if(UseEquityTarget && AccountInfoDouble(ACCOUNT_EQUITY) >= InitialBalance * TargetMultiplier)
   {
      CloseBasket();
      TargetReached = true;
      Print("ЦЕЛЬ РАЗГОНА ДОСТИГНУТА! Эквити=", DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2));
      Alert("CentGrid: цель разгона достигнута на ", _Symbol);
      return;
   }

   if(MaxDrawdownPercent > 0 &&
      AccountInfoDouble(ACCOUNT_EQUITY) <= InitialBalance * (1.0 - MaxDrawdownPercent / 100.0))
   {
      CloseBasket();
      StoppedByDrawdown = true;
      Print("АВАРИЙНЫЙ ВЫХОД по просадке. Эквити=", DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2));
      Alert("CentGrid: аварийный выход по просадке на ", _Symbol);
      return;
   }

   double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   if(point <= 0) return;
   if((tick.ask - tick.bid) / point > MaxSpreadPoints) return;

   int orders = CountBasket();
   if(orders == 0)
      TryEntry(tick);
   else
   {
      if(GetBasketProfitPoints() >= BasketTakeProfitPoints)
      {
         CloseBasket();
         return;
      }
      if(orders < MaxOrders)
         TryAveraging(tick, orders);
   }
}

//+------------------------------------------------------------------+
void TryEntry(const MqlTick &tick)
{
   double ma[], rsi[];
   if(CopyBuffer(hMA, 0, 0, 1, ma) < 1) return;
   if(CopyBuffer(hRSI, 0, 0, 1, rsi) < 1) return;
   double point = SymbolInfoDouble(_Symbol, SYMBOL_POINT);

   double lot = NormalizeLot(StartLot);
   if(lot <= 0) return;

   if(tick.ask < ma[0] - DeviationPoints * point && rsi[0] < RSI_Oversold)
   {
      if(!trade.Buy(lot, _Symbol, tick.ask, 0, 0, "Grid_Buy"))
         Print("Grid Buy ошибка: ", trade.ResultRetcodeDescription());
   }
   else if(tick.bid > ma[0] + DeviationPoints * point && rsi[0] > RSI_Overbought)
   {
      if(!trade.Sell(lot, _Symbol, tick.bid, 0, 0, "Grid_Sell"))
         Print("Grid Sell ошибка: ", trade.ResultRetcodeDescription());
   }
}

//+------------------------------------------------------------------+
void TryAveraging(const MqlTick &tick, int orders)
{
   int      dir           = 0;
   double   lastOpenPrice = 0;
   double   lastLot       = 0;
   datetime lastTime      = 0;

   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong posTicket = PositionGetTicket(i);
      if(posTicket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;
      if(orders == 0 || PositionGetInteger(POSITION_TIME) > lastTime)
      {
         dir            = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? 1 : -1;
         lastOpenPrice  = PositionGetDouble(POSITION_PRICE_OPEN);
         lastLot        = PositionGetDouble(POSITION_VOLUME);
         lastTime       = (datetime)PositionGetInteger(POSITION_TIME);
      }
   }
   if(dir == 0) return;

   double point   = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   double step    = StepPoints * MathPow(StepMultiplier, orders - 1);
   double nextLot = NormalizeLot(lastLot * LotMultiplier);
   if(nextLot <= 0) return;

   if(dir == 1 && tick.bid <= lastOpenPrice - step * point)
   {
      if(!trade.Buy(nextLot, _Symbol, tick.bid, 0, 0, "Grid_Avg_Buy"))
         Print("Grid Avg Buy ошибка: ", trade.ResultRetcodeDescription());
   }
   else if(dir == -1 && tick.ask >= lastOpenPrice + step * point)
   {
      if(!trade.Sell(nextLot, _Symbol, tick.ask, 0, 0, "Grid_Avg_Sell"))
         Print("Grid Avg Sell ошибка: ", trade.ResultRetcodeDescription());
   }
}

//+------------------------------------------------------------------+
//| Взвешенная прибыль корзины в пунктах                             |
//+------------------------------------------------------------------+
double GetBasketProfitPoints()
{
   double totalLots  = 0;
   double profitMoney = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong posTicket = PositionGetTicket(i);
      if(posTicket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if(PositionGetInteger(POSITION_MAGIC) != MagicNumber) continue;
      totalLots   += PositionGetDouble(POSITION_VOLUME);
      profitMoney += PositionGetDouble(POSITION_PROFIT) + PositionGetDouble(POSITION_SWAP);
   }
   if(totalLots <= 0) return 0;
   double tickValue = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double tickSize  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double point     = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   if(tickValue <= 0 || tickSize <= 0 || point <= 0) return 0;
   double valuePerPointPerLot = tickValue / tickSize * point;
   if(valuePerPointPerLot <= 0) return 0;
   return profitMoney / (valuePerPointPerLot * totalLots);
}

//+------------------------------------------------------------------+
int CountBasket()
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

void CloseBasket()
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
   return "CentGrid_Bal_" + IntegerToString(AccountInfoInteger(ACCOUNT_LOGIN)) + "_" +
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
