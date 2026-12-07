//+------------------------------------------------------------------+
//|                                  CentGrid_MeanReversion.mq4      |
//|              Adaptive grid / mean reversion for cent accounts    |
//|                                                                  |
//|  Счёт 2 портфеля: торговля возвратом к среднему на кросс-курсах.  |
//|  Вход при отклонении цены от MA + экстремальном RSI, усреднение   |
//|  динамическим шагом, закрытие корзины по тейку.                   |
//|                                                                  |
//|  Инструменты: AUDCAD, AUDNZD, NZDCAD (H1).                        |
//|  ВНИМАНИЕ: сетка сливает на затяжном тренде — обязателен         |
//|  MaxDrawdownPercent и тест на истории с учётом спреда.           |
//+------------------------------------------------------------------+
#property strict
#property version   "1.10"
#property description "Adaptive mean-reversion grid with basket take-profit"

//--- Входные параметры
input double   StartLot              = 0.10;   // Начальный лот корзины
input double   LotMultiplier         = 1.30;   // Множитель лота при усреднении
input int      MAPeriod              = 50;     // Период средней
input int      DeviationPoints       = 200;    // Отклонение от MA для входа
input int      RSIPeriod             = 14;     // Период RSI
input int      RSI_Oversold          = 30;     // RSI перепроданности (вход BUY)
input int      RSI_Overbought        = 70;     // RSI перекупленности (вход SELL)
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

//+------------------------------------------------------------------+
int OnInit()
{
   InitialBalance = LoadInitialBalance();
   if(InitialBalance <= 0)
   {
      InitialBalance = AccountBalance();
      SaveInitialBalance(InitialBalance);
   }
   Print("CentGrid_MeanReversion запущен. Symbol=", Symbol(),
         " InitialBalance=", DoubleToString(InitialBalance, 2),
         " TargetEquity=", DoubleToString(InitialBalance * TargetMultiplier, 2));
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   Print("CentGrid_MeanReversion остановлен. Reason=", reason);
}

//+------------------------------------------------------------------+
void OnTick()
{
   if(TargetReached || StoppedByDrawdown) return;
   RefreshRates();

   // 1. Цель разгона
   if(UseEquityTarget && AccountEquity() >= InitialBalance * TargetMultiplier)
   {
      CloseBasket();
      TargetReached = true;
      Print("ЦЕЛЬ РАЗГОНА ДОСТИГНУТА! Эквити=", DoubleToString(AccountEquity(), 2));
      Alert("CentGrid: цель разгона достигнута на ", Symbol());
      return;
   }

   // 2. Аварийный выход
   if(MaxDrawdownPercent > 0 &&
      AccountEquity() <= InitialBalance * (1.0 - MaxDrawdownPercent / 100.0))
   {
      CloseBasket();
      StoppedByDrawdown = true;
      Print("АВАРИЙНЫЙ ВЫХОД по просадке. Эквити=", DoubleToString(AccountEquity(), 2));
      Alert("CentGrid: аварийный выход по просадке на ", Symbol());
      return;
   }

   if((Ask - Bid) / Point > MaxSpreadPoints) return;

   int orders = CountBasket();
   if(orders == 0)
      TryEntry();
   else
   {
      // Тейк корзины
      if(GetBasketProfitPoints() >= BasketTakeProfitPoints)
      {
         CloseBasket();
         return;
      }
      if(orders < MaxOrders)
         TryAveraging(orders);
   }
}

//+------------------------------------------------------------------+
//| Вход: отклонение от MA + RSI                                       |
//+------------------------------------------------------------------+
void TryEntry()
{
   double ma  = iMA(Symbol(), Period(), MAPeriod, 0, MODE_EMA, PRICE_CLOSE, 0);
   double rsi = iRSI(Symbol(), Period(), RSIPeriod, PRICE_CLOSE, 0);
   if(ma <= 0 || rsi <= 0) return;

   double lot = NormalizeLot(StartLot);
   if(lot <= 0) return;

   // Цена ушла далеко вниз от средней + RSI перепродан -> ждём возврат вверх
   if(Ask < ma - DeviationPoints * Point && rsi < RSI_Oversold)
   {
      if(AccountFreeMarginCheck(Symbol(), OP_BUY, lot) > 0)
      {
         int t = OrderSend(Symbol(), OP_BUY, lot, Ask, SlippagePoints,
                           0, 0, "Grid_Buy", MagicNumber, 0, clrGreen);
         if(t < 0) Print("Grid BUY ошибка: ", GetLastError());
      }
   }
   // Цена ушла далеко вверх + RSI перекуплен -> ждём возврат вниз
   else if(Bid > ma + DeviationPoints * Point && rsi > RSI_Overbought)
   {
      if(AccountFreeMarginCheck(Symbol(), OP_SELL, lot) > 0)
      {
         int t = OrderSend(Symbol(), OP_SELL, lot, Bid, SlippagePoints,
                           0, 0, "Grid_Sell", MagicNumber, 0, clrRed);
         if(t < 0) Print("Grid SELL ошибка: ", GetLastError());
      }
   }
}

//+------------------------------------------------------------------+
//| Усреднение динамическим шагом                                    |
//+------------------------------------------------------------------+
void TryAveraging(int orders)
{
   int    dir           = 0;
   double lastOpenPrice = 0;
   double lastLot       = 0;
   datetime lastTime    = 0;

   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES)) continue;
      if(OrderSymbol() != Symbol() || OrderMagicNumber() != MagicNumber) continue;
      if(orders == 0 || OrderOpenTime() > lastTime)
      {
         dir            = (OrderType() == OP_BUY) ? 1 : -1;
         lastOpenPrice  = OrderOpenPrice();
         lastLot        = OrderLots();
         lastTime       = OrderOpenTime();
      }
   }
   if(dir == 0) return;

   double step = StepPoints * MathPow(StepMultiplier, orders - 1);
   double nextLot = NormalizeLot(lastLot * LotMultiplier);
   if(nextLot <= 0) return;

   if(dir == 1 && Bid <= lastOpenPrice - step * Point)
   {
      if(AccountFreeMarginCheck(Symbol(), OP_BUY, nextLot) > 0)
      {
         int t = OrderSend(Symbol(), OP_BUY, nextLot, Bid, SlippagePoints,
                           0, 0, "Grid_Avg_Buy", MagicNumber, 0, clrGreen);
         if(t < 0) Print("Grid Avg BUY ошибка: ", GetLastError());
      }
   }
   else if(dir == -1 && Ask >= lastOpenPrice + step * Point)
   {
      if(AccountFreeMarginCheck(Symbol(), OP_SELL, nextLot) > 0)
      {
         int t = OrderSend(Symbol(), OP_SELL, nextLot, Ask, SlippagePoints,
                           0, 0, "Grid_Avg_Sell", MagicNumber, 0, clrRed);
         if(t < 0) Print("Grid Avg SELL ошибка: ", GetLastError());
      }
   }
}

//+------------------------------------------------------------------+
//| Взвешенная прибыль корзины в пунктах                             |
//+------------------------------------------------------------------+
double GetBasketProfitPoints()
{
   double totalLots = 0;
   double profitMoney = 0;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES)) continue;
      if(OrderSymbol() != Symbol() || OrderMagicNumber() != MagicNumber) continue;
      totalLots += OrderLots();
      profitMoney += OrderProfit() + OrderSwap() + OrderCommission();
   }
   if(totalLots <= 0) return 0;
   // Переводим деньги в пункты через стоимость пункта на 1 лот
   double tickValue = MarketInfo(Symbol(), MODE_TICKVALUE);
   double tickSize  = MarketInfo(Symbol(), MODE_TICKSIZE);
   if(tickValue <= 0 || tickSize <= 0) return 0;
   double valuePerPointPerLot = tickValue / tickSize * Point;
   if(valuePerPointPerLot <= 0) return 0;
   return profitMoney / (valuePerPointPerLot * totalLots);
}

//+------------------------------------------------------------------+
int CountBasket()
{
   int count = 0;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES)) continue;
      if(OrderSymbol() == Symbol() && OrderMagicNumber() == MagicNumber) count++;
   }
   return count;
}

void CloseBasket()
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
   return "CentGrid_Bal_" + IntegerToString(AccountNumber()) + "_" +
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
