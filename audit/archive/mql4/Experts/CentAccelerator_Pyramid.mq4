//+------------------------------------------------------------------+
//|                                     CentAccelerator_Pyramid.mq4  |
//|                        Aggressive Trend Pyramiding for Cent Accs |
//|                                                                  |
//|  Счёт 1 портфеля: трендовый пирамидинг на пробоях.               |
//|  Вход по каналу Дончиана, доливка ТОЛЬКО по тренду (в прибыль),   |
//|  трейлинг-стоп на каждую позицию, авто-выход по цели разгона.    |
//|                                                                  |
//|  Инструменты: XAUUSD, GBPJPY, EURUSD (H1/M15).                   |
//|  Таймфрейм: M15-H1. Тестировать на демо минимум 3-6 мес.          |
//+------------------------------------------------------------------+
#property strict
#property version   "1.10"
#property description "Trend pyramiding EA for cent accounts with equity-target auto exit"

//--- Входные параметры
input double   StartLot            = 0.10;   // Начальный лот (на 1000-2000 центов)
input double   LotMultiplier       = 1.30;   // Множитель доливки по тренду
input int      StepPoints          = 150;    // Шаг доливки в пунктах (5-знак)
input int      TrailingStop        = 120;    // Трейлинг-стоп в пунктах
input int      BreakoutPeriod      = 20;     // Период канала пробоя (Дончиан)
input double   TargetMultiplier    = 3.0;    // Цель разгона (3.0 = x3, +200%)
input double   MaxDrawdownPercent  = 40.0;   // Аварийный выход при просадке, %
input int      MaxOrders           = 8;      // Макс. число позиций в пирамиде
input int      MaxSpreadPoints     = 30;     // Макс. спред в пунктах
input int      SlippagePoints      = 30;     // Допустимый сдвиг цены
input bool     UseEquityTarget     = true;   // Включить авто-выход по цели
input int      MagicNumber         = 77701;  // Magic number

//--- Глобальное состояние
double InitialBalance = 0;
bool   TargetReached  = false;
bool   StoppedByDrawdown = false;

//+------------------------------------------------------------------+
//| Expert initialization                                            |
//+------------------------------------------------------------------+
int OnInit()
{
   InitialBalance = LoadInitialBalance();
   if(InitialBalance <= 0)
   {
      InitialBalance = AccountBalance();
      SaveInitialBalance(InitialBalance);
   }
   Print("CentAccelerator_Pyramid запущен. Symbol=", Symbol(),
         " TF=", IntegerToString(Period()),
         " InitialBalance=", DoubleToString(InitialBalance, 2),
         " TargetEquity=", DoubleToString(InitialBalance * TargetMultiplier, 2));
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Expert deinitialization                                          |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   Print("CentAccelerator_Pyramid остановлен. Reason=", reason);
}

//+------------------------------------------------------------------+
//| Main tick                                                        |
//+------------------------------------------------------------------+
void OnTick()
{
   if(TargetReached || StoppedByDrawdown) return;

   RefreshRates();

   // 1. Проверка цели разгона по эквити
   if(UseEquityTarget && AccountEquity() >= InitialBalance * TargetMultiplier)
   {
      CloseAllOrders();
      TargetReached = true;
      Print("ЦЕЛЬ РАЗГОНА ДОСТИГНУТА! Эквити=", DoubleToString(AccountEquity(), 2),
            " Target=", DoubleToString(InitialBalance * TargetMultiplier, 2),
            ". Все позиции закрыты, торговля остановлена.");
      Alert("CentAccelerator: цель разгона достигнута на ", Symbol());
      return;
   }

   // 2. Аварийный выход при чрезмерной просадке
   if(MaxDrawdownPercent > 0 &&
      AccountEquity() <= InitialBalance * (1.0 - MaxDrawdownPercent / 100.0))
   {
      CloseAllOrders();
      StoppedByDrawdown = true;
      Print("АВАРИЙНЫЙ ВЫХОД: просадка превысила ", DoubleToString(MaxDrawdownPercent, 1),
            "%. Эквити=", DoubleToString(AccountEquity(), 2));
      Alert("CentAccelerator: аварийный выход по просадке на ", Symbol());
      return;
   }

   // 3. Фильтр спреда
   if((Ask - Bid) / Point > MaxSpreadPoints) return;

   // 4. Сопровождение (трейлинг)
   ManageTrailing();

   // 5. Вход / доливка
   int orders = CountOrders();
   if(orders == 0)
      TryEntry();
   else if(orders < MaxOrders)
      CheckPyramiding();
}

//+------------------------------------------------------------------+
//| Вход по пробою канала Дончиана                                   |
//+------------------------------------------------------------------+
void TryEntry()
{
   int hiIdx = iHighest(Symbol(), Period(), MODE_HIGH, BreakoutPeriod, 1);
   int loIdx = iLowest(Symbol(), Period(), MODE_LOW, BreakoutPeriod, 1);
   if(hiIdx < 0 || loIdx < 0) return;

   double highLevel = iHigh(Symbol(), Period(), hiIdx);
   double lowLevel  = iLow(Symbol(), Period(), loIdx);

   double lot = NormalizeLot(StartLot);
   if(lot <= 0) return;

   if(Ask > highLevel)
   {
      if(AccountFreeMarginCheck(Symbol(), OP_BUY, lot) > 0)
      {
         int ticket = OrderSend(Symbol(), OP_BUY, lot, Ask, SlippagePoints,
                                0, 0, "Accel_Buy", MagicNumber, 0, clrGreen);
         if(ticket < 0) Print("OrderSend BUY ошибка: ", GetLastError());
      }
   }
   else if(Bid < lowLevel)
   {
      if(AccountFreeMarginCheck(Symbol(), OP_SELL, lot) > 0)
      {
         int ticket = OrderSend(Symbol(), OP_SELL, lot, Bid, SlippagePoints,
                                0, 0, "Accel_Sell", MagicNumber, 0, clrRed);
         if(ticket < 0) Print("OrderSend SELL ошибка: ", GetLastError());
      }
   }
}

//+------------------------------------------------------------------+
//| Пирамидинг: доливка только в сторону прибыли                     |
//+------------------------------------------------------------------+
void CheckPyramiding()
{
   int    lastType      = -1;
   double lastOpenPrice = 0;
   double lastLot       = 0;
   datetime lastOpenTime = 0;
   int    total         = 0;

   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES)) continue;
      if(OrderSymbol() != Symbol() || OrderMagicNumber() != MagicNumber) continue;
      if(total == 0 || OrderOpenTime() > lastOpenTime)
      {
         lastType       = OrderType();
         lastOpenPrice  = OrderOpenPrice();
         lastLot        = OrderLots();
         lastOpenTime   = OrderOpenTime();
      }
      total++;
   }
   if(total == 0 || lastType < 0) return;

   double nextLot = NormalizeLot(lastLot * LotMultiplier);
   if(nextLot <= 0) return;

   if(lastType == OP_BUY && Ask >= lastOpenPrice + StepPoints * Point)
   {
      if(AccountFreeMarginCheck(Symbol(), OP_BUY, nextLot) > 0)
      {
         int t = OrderSend(Symbol(), OP_BUY, nextLot, Ask, SlippagePoints,
                           0, 0, "Pyramid_Buy", MagicNumber, 0, clrGreen);
         if(t < 0) Print("Pyramid BUY ошибка: ", GetLastError());
      }
   }
   else if(lastType == OP_SELL && Bid <= lastOpenPrice - StepPoints * Point)
   {
      if(AccountFreeMarginCheck(Symbol(), OP_SELL, nextLot) > 0)
      {
         int t = OrderSend(Symbol(), OP_SELL, nextLot, Bid, SlippagePoints,
                           0, 0, "Pyramid_Sell", MagicNumber, 0, clrRed);
         if(t < 0) Print("Pyramid SELL ошибка: ", GetLastError());
      }
   }
}

//+------------------------------------------------------------------+
//| Трейлинг-стоп по каждой позиции                                  |
//+------------------------------------------------------------------+
void ManageTrailing()
{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES)) continue;
      if(OrderSymbol() != Symbol() || OrderMagicNumber() != MagicNumber) continue;

      if(OrderType() == OP_BUY)
      {
         if(Bid - OrderOpenPrice() > TrailingStop * Point)
         {
            double newSL = NormalizeDouble(Bid - TrailingStop * Point, Digits);
            if(OrderStopLoss() < newSL || OrderStopLoss() == 0)
               if(!OrderModify(OrderTicket(), OrderOpenPrice(), newSL, 0, 0, clrNONE))
                  Print("Modify BUY ошибка: ", GetLastError());
         }
      }
      else if(OrderType() == OP_SELL)
      {
         if(OrderOpenPrice() - Ask > TrailingStop * Point)
         {
            double newSL = NormalizeDouble(Ask + TrailingStop * Point, Digits);
            if(OrderStopLoss() > newSL || OrderStopLoss() == 0)
               if(!OrderModify(OrderTicket(), OrderOpenPrice(), newSL, 0, 0, clrNONE))
                  Print("Modify SELL ошибка: ", GetLastError());
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Подсчёт позиций советника                                        |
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

//+------------------------------------------------------------------+
//| Закрытие всех позиций советника                                  |
//+------------------------------------------------------------------+
void CloseAllOrders()
{
   RefreshRates();
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES)) continue;
      if(OrderSymbol() != Symbol() || OrderMagicNumber() != MagicNumber) continue;

      RefreshRates();
      if(OrderType() == OP_BUY)
      {
         if(!OrderClose(OrderTicket(), OrderLots(), Bid, SlippagePoints, clrNONE))
            Print("Close BUY ошибка: ", GetLastError());
      }
      else if(OrderType() == OP_SELL)
      {
         if(!OrderClose(OrderTicket(), OrderLots(), Ask, SlippagePoints, clrNONE))
            Print("Close SELL ошибка: ", GetLastError());
      }
   }
}

//+------------------------------------------------------------------+
//| Нормализация лота по требованиям брокера                         |
//+------------------------------------------------------------------+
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

//+------------------------------------------------------------------+
//| Сохранение стартового баланса (переживает рестарт терминала)      |
//+------------------------------------------------------------------+
string BalanceKey()
{
   return "CentAccel_Bal_" + IntegerToString(AccountNumber()) + "_" +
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
