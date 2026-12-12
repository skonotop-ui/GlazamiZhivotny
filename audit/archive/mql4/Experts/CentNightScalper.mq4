//+------------------------------------------------------------------+
//|                                   CentNightScalper.mq4           |
//|              Asian-session scalper for cent accounts             |
//|                                                                  |
//|  Счёт 3 портфеля: ночной скальпинг на спокойном рынке.           |
//|  Торговля только в заданные часы (по серверному времени),        |
//|  вход на мини-пробое + фильтр EMA, короткий SL/TP, трейлинг.     |
//|                                                                  |
//|  Инструменты: EURCHF, USDCAD (M5-M15).                           |
//|  Одна позиция за раз. Не торговать в новости.                    |
//+------------------------------------------------------------------+
#property strict
#property version   "1.10"
#property description "Night/Asian session scalper with time filter and short SL/TP"

//--- Входные параметры
input double   StartLot          = 0.10;   // Лот сделки
input int      StartHour         = 0;      // Начало сессии (серверное время)
input int      EndHour           = 7;      // Конец сессии (серверное время)
input int      EMAPeriod         = 20;     // Период EMA-фильтра
input int      BreakoutBars      = 5;      // Баров для мини-пробоя
input int      StopLossPoints    = 80;     // Стоп-лосс в пунктах
input int      TakeProfitPoints  = 120;    // Тейк-профит в пунктах
input int      TrailingStopPoints= 50;     // Трейлинг после +50 пунктов
input int      MaxHoldingMinutes = 120;    // Макс. время в сделке
input double   TargetMultiplier  = 3.0;    // Цель разгона (x3)
input double   MaxDrawdownPercent= 30.0;   // Аварийный выход, %
input int      MaxSpreadPoints   = 20;     // Макс. спред
input int      SlippagePoints    = 20;     // Допустимый сдвиг цены
input bool     UseEquityTarget   = true;   // Авто-выход по цели
input int      MagicNumber       = 77703;  // Magic number

double InitialBalance = 0;
bool   TargetReached  = false;
bool   StoppedByDrawdown = false;

//+------------------------------------------------------------------+
int OnInit()
{
   InitialBalance = LoadInitialBalance();
   if(InitialBalance <= 0)
   {
      InitialBalance = AccountBalance();
      SaveInitialBalance(InitialBalance);
   }
   Print("CentNightScalper запущен. Symbol=", Symbol(),
         " Session=", StartHour, "-", EndHour,
         " InitialBalance=", DoubleToString(InitialBalance, 2));
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   Print("CentNightScalper остановлен. Reason=", reason);
}

//+------------------------------------------------------------------+
void OnTick()
{
   if(TargetReached || StoppedByDrawdown) return;
   RefreshRates();

   // 1. Цель разгона
   if(UseEquityTarget && AccountEquity() >= InitialBalance * TargetMultiplier)
   {
      CloseAll();
      TargetReached = true;
      Print("ЦЕЛЬ РАЗГОНА ДОСТИГНУТА! Эквити=", DoubleToString(AccountEquity(), 2));
      Alert("CentNightScalper: цель разгона достигнута на ", Symbol());
      return;
   }

   // 2. Аварийный выход
   if(MaxDrawdownPercent > 0 &&
      AccountEquity() <= InitialBalance * (1.0 - MaxDrawdownPercent / 100.0))
   {
      CloseAll();
      StoppedByDrawdown = true;
      Print("АВАРИЙНЫЙ ВЫХОД по просадке. Эквити=", DoubleToString(AccountEquity(), 2));
      Alert("CentNightScalper: аварийный выход по просадке на ", Symbol());
      return;
   }

   if((Ask - Bid) / Point > MaxSpreadPoints) return;

   ManageTrailing();
   ManageTimeStop();

   if(CountOrders() > 0) return;          // одна позиция за раз
   if(!InSession()) return;               // вне сессии — не входим

   TryEntry();
}

//+------------------------------------------------------------------+
//| Проверка торгового времени (серверное время)                     |
//+------------------------------------------------------------------+
bool InSession()
{
   int h = TimeHour(TimeCurrent());
   if(StartHour <= EndHour) return (h >= StartHour && h < EndHour);
   return (h >= StartHour || h < EndHour); // сессия через полночь
}

//+------------------------------------------------------------------+
//| Вход: мини-пробой + EMA-фильтр                                   |
//+------------------------------------------------------------------+
void TryEntry()
{
   int hiIdx = iHighest(Symbol(), Period(), MODE_HIGH, BreakoutBars, 1);
   int loIdx = iLowest(Symbol(), Period(), MODE_LOW, BreakoutBars, 1);
   if(hiIdx < 0 || loIdx < 0) return;

   double highLevel = iHigh(Symbol(), Period(), hiIdx);
   double lowLevel  = iLow(Symbol(), Period(), loIdx);
   double ema       = iMA(Symbol(), Period(), EMAPeriod, 0, MODE_EMA, PRICE_CLOSE, 0);
   if(ema <= 0) return;

   double lot = NormalizeLot(StartLot);
   if(lot <= 0) return;

   if(Ask > highLevel && Ask > ema)
   {
      if(AccountFreeMarginCheck(Symbol(), OP_BUY, lot) <= 0) return;
      double sl = NormalizeDouble(Ask - StopLossPoints * Point, Digits);
      double tp = NormalizeDouble(Ask + TakeProfitPoints * Point, Digits);
      int t = OrderSend(Symbol(), OP_BUY, lot, Ask, SlippagePoints, sl, tp,
                        "Night_Buy", MagicNumber, 0, clrGreen);
      if(t < 0) Print("Night BUY ошибка: ", GetLastError());
   }
   else if(Bid < lowLevel && Bid < ema)
   {
      if(AccountFreeMarginCheck(Symbol(), OP_SELL, lot) <= 0) return;
      double sl = NormalizeDouble(Bid + StopLossPoints * Point, Digits);
      double tp = NormalizeDouble(Bid - TakeProfitPoints * Point, Digits);
      int t = OrderSend(Symbol(), OP_SELL, lot, Bid, SlippagePoints, sl, tp,
                        "Night_Sell", MagicNumber, 0, clrRed);
      if(t < 0) Print("Night SELL ошибка: ", GetLastError());
   }
}

//+------------------------------------------------------------------+
//| Трейлинг после достижения порога                                 |
//+------------------------------------------------------------------+
void ManageTrailing()
{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES)) continue;
      if(OrderSymbol() != Symbol() || OrderMagicNumber() != MagicNumber) continue;

      if(OrderType() == OP_BUY)
      {
         if(Bid - OrderOpenPrice() > TrailingStopPoints * Point)
         {
            double newSL = NormalizeDouble(Bid - TrailingStopPoints * Point, Digits);
            if(OrderStopLoss() < newSL || OrderStopLoss() == 0)
               if(!OrderModify(OrderTicket(), OrderOpenPrice(), newSL, OrderTakeProfit(), 0, clrNONE))
                  Print("Modify BUY ошибка: ", GetLastError());
         }
      }
      else if(OrderType() == OP_SELL)
      {
         if(OrderOpenPrice() - Ask > TrailingStopPoints * Point)
         {
            double newSL = NormalizeDouble(Ask + TrailingStopPoints * Point, Digits);
            if(OrderStopLoss() > newSL || OrderStopLoss() == 0)
               if(!OrderModify(OrderTicket(), OrderOpenPrice(), newSL, OrderTakeProfit(), 0, clrNONE))
                  Print("Modify SELL ошибка: ", GetLastError());
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Закрытие по времени удержания                                    |
//+------------------------------------------------------------------+
void ManageTimeStop()
{
   if(MaxHoldingMinutes <= 0) return;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES)) continue;
      if(OrderSymbol() != Symbol() || OrderMagicNumber() != MagicNumber) continue;
      if(TimeCurrent() - OrderOpenTime() > MaxHoldingMinutes * 60)
      {
         RefreshRates();
         if(OrderType() == OP_BUY)
            OrderClose(OrderTicket(), OrderLots(), Bid, SlippagePoints, clrNONE);
         else if(OrderType() == OP_SELL)
            OrderClose(OrderTicket(), OrderLots(), Ask, SlippagePoints, clrNONE);
      }
   }
}

//+------------------------------------------------------------------+
int CountOrders()
{
   int count = 0;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES)) continue;
      if(OrderSymbol() == Symbol() && OrderMagicNumber() == MagicNumber) count++;
   }
   return count;
}

void CloseAll()
{
   RefreshRates();
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES)) continue;
      if(OrderSymbol() != Symbol() || OrderMagicNumber() != MagicNumber) continue;
      RefreshRates();
      if(OrderType() == OP_BUY)
         OrderClose(OrderTicket(), OrderLots(), Bid, SlippagePoints, clrNONE);
      else if(OrderType() == OP_SELL)
         OrderClose(OrderTicket(), OrderLots(), Ask, SlippagePoints, clrNONE);
   }
}

double NormalizeLot(double lot)
{
   double minLot = MarketInfo(Symbol(), MODE_MINLOT);
   double maxLot = MarketInfo(Symbol(), MODE_MAXLOT);
   double step   = MarketInfo(Symbol(), MODE_LOTSTEP);
   if(step <= 0) step = 0.01;
   lot = MathFloor(lot / step) * step;
   lot = NormalizeDouble(lot, 2);
   if(lot < minLot) lot = minLot;
   if(lot > maxLot) lot = maxLot;
   return lot;
}

string BalanceKey()
{
   return "CentNight_Bal_" + IntegerToString(AccountNumber()) + "_" +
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
