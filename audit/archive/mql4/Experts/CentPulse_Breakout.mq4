//+------------------------------------------------------------------+
//|                                   CentPulse_Breakout.mq4         |
//|              Impulse / session-open breakout for cent accounts   |
//|                                                                  |
//|  Счёт 4 портфеля: импульсный пробойник на открытии Лондона /     |
//|  Нью-Йорка. Вход при расширении волатильности (ATR) + пробой     |
//|  канала, быстрый трейлинг, жёсткий тайм-стоп.                    |
//|                                                                  |
//|  Инструменты: GBPJPY, XAUUSD, EURUSD (M5-M15).                   |
//|  Не использовать в красные новости — импульс там непредсказуем.  |
//+------------------------------------------------------------------+
#property strict
#property version   "1.10"
#property description "Impulse breakout EA with ATR expansion filter"

//--- Входные параметры
input double   StartLot            = 0.10;   // Лот сделки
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

//+------------------------------------------------------------------+
int OnInit()
{
   InitialBalance = LoadInitialBalance();
   if(InitialBalance <= 0)
   {
      InitialBalance = AccountBalance();
      SaveInitialBalance(InitialBalance);
   }
   Print("CentPulse_Breakout запущен. Symbol=", Symbol(),
         " Session=", StartHour, "-", EndHour,
         " InitialBalance=", DoubleToString(InitialBalance, 2));
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   Print("CentPulse_Breakout остановлен. Reason=", reason);
}

//+------------------------------------------------------------------+
void OnTick()
{
   if(TargetReached || StoppedByDrawdown) return;
   RefreshRates();

   if(UseEquityTarget && AccountEquity() >= InitialBalance * TargetMultiplier)
   {
      CloseAll();
      TargetReached = true;
      Print("ЦЕЛЬ РАЗГОНА ДОСТИГНУТА! Эквити=", DoubleToString(AccountEquity(), 2));
      Alert("CentPulse: цель разгона достигнута на ", Symbol());
      return;
   }

   if(MaxDrawdownPercent > 0 &&
      AccountEquity() <= InitialBalance * (1.0 - MaxDrawdownPercent / 100.0))
   {
      CloseAll();
      StoppedByDrawdown = true;
      Print("АВАРИЙНЫЙ ВЫХОД по просадке. Эквити=", DoubleToString(AccountEquity(), 2));
      Alert("CentPulse: аварийный выход по просадке на ", Symbol());
      return;
   }

   if((Ask - Bid) / Point > MaxSpreadPoints) return;

   ManageTrailing();
   ManageTimeStop();

   if(CountOrders() > 0) return;
   if(!InSession()) return;

   TryEntry();
}

bool InSession()
{
   int h = TimeHour(TimeCurrent());
   if(StartHour <= EndHour) return (h >= StartHour && h < EndHour);
   return (h >= StartHour || h < EndHour);
}

//+------------------------------------------------------------------+
//| Вход: ATR-расширение + пробой канала                             |
//+------------------------------------------------------------------+
void TryEntry()
{
   double atrNow  = iATR(Symbol(), Period(), ATRPeriod, 0);
   double atrPrev = iATR(Symbol(), Period(), ATRPeriod, 1);
   if(atrNow <= 0 || atrPrev <= 0) return;

   // Волатильность резко выросла — импульс
   if(atrNow < atrPrev * ATRMultiplier) return;

   int hiIdx = iHighest(Symbol(), Period(), MODE_HIGH, BreakoutBars, 1);
   int loIdx = iLowest(Symbol(), Period(), MODE_LOW, BreakoutBars, 1);
   if(hiIdx < 0 || loIdx < 0) return;

   double highLevel = iHigh(Symbol(), Period(), hiIdx);
   double lowLevel  = iLow(Symbol(), Period(), loIdx);

   double lot = NormalizeLot(StartLot);
   if(lot <= 0) return;

   if(Ask > highLevel)
   {
      if(AccountFreeMarginCheck(Symbol(), OP_BUY, lot) <= 0) return;
      double sl = NormalizeDouble(Ask - StopLossPoints * Point, Digits);
      int t = OrderSend(Symbol(), OP_BUY, lot, Ask, SlippagePoints, sl, 0,
                        "Pulse_Buy", MagicNumber, 0, clrGreen);
      if(t < 0) Print("Pulse BUY ошибка: ", GetLastError());
   }
   else if(Bid < lowLevel)
   {
      if(AccountFreeMarginCheck(Symbol(), OP_SELL, lot) <= 0) return;
      double sl = NormalizeDouble(Bid + StopLossPoints * Point, Digits);
      int t = OrderSend(Symbol(), OP_SELL, lot, Bid, SlippagePoints, sl, 0,
                        "Pulse_Sell", MagicNumber, 0, clrRed);
      if(t < 0) Print("Pulse SELL ошибка: ", GetLastError());
   }
}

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
   return "CentPulse_Bal_" + IntegerToString(AccountNumber()) + "_" +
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
