//+------------------------------------------------------------------+
//|                                    PortfolioController.mq4       |
//|        Контроллер портфеля центовых счетов (рубильник + отчёт)  |
//|                                                                  |
//|  Ставится ОДИН раз на любой график (например, EURUSD M15).      |
//|  Следит за эквити счёта: при достижении цели закрывает ВСЕ позиции  |
//|  портфеля (все magic 77701-77704) и выводит отчёт.               |
//|                                                                  |
//|  Каждый советник пула сам закрывается по своей цели, контроллер —|
//|  страховка на случай зависания советника и общий дашборд.        |
//+------------------------------------------------------------------+
#property strict
#property version   "1.10"
#property description "Portfolio equity-target controller and dashboard"

//--- Входные параметры
input double   TargetMultiplier    = 3.0;    // Цель разгона (x3)
input bool     CloseAllOnTarget    = true;   // Закрывать все позиции при цели
input int      MagicFrom           = 77701;  // Диапазон magic портфеля
input int      MagicTo             = 77704;
input int      SlippagePoints      = 30;     // Допустимый сдвиг цены
input bool     ShowDashboard       = true;   // Показывать дашборд на графике

double InitialBalance = 0;
bool   TargetReached  = false;

//+------------------------------------------------------------------+
int OnInit()
{
   InitialBalance = LoadInitialBalance();
   if(InitialBalance <= 0)
   {
      InitialBalance = AccountBalance();
      SaveInitialBalance(InitialBalance);
   }
   Print("PortfolioController запущен. Account=", AccountNumber(),
         " InitialBalance=", DoubleToString(InitialBalance, 2),
         " TargetEquity=", DoubleToString(InitialBalance * TargetMultiplier, 2));
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   Comment("");
   Print("PortfolioController остановлен. Reason=", reason);
}

//+------------------------------------------------------------------+
void OnTick()
{
   if(TargetReached) return;

   double target = InitialBalance * TargetMultiplier;

   if(ShowDashboard) DrawDashboard(target);

   if(AccountEquity() >= target)
   {
      TargetReached = true;
      Print("ПОРТФЕЛЬ: ЦЕЛЬ ДОСТИГНУТА! Эквити=", DoubleToString(AccountEquity(), 2),
            " Target=", DoubleToString(target, 2));
      Alert("PortfolioController: цель разгона достигнута! Эквити=",
            DoubleToString(AccountEquity(), 2));
      if(CloseAllOnTarget) CloseAllPortfolioOrders();
      PrintReport();
   }
}

//+------------------------------------------------------------------+
//| Дашборд на графике                                               |
//+------------------------------------------------------------------+
void DrawDashboard(double target)
{
   double floating = AccountEquity() - AccountBalance();
   double progress = 0;
   if(target > InitialBalance)
      progress = (AccountEquity() - InitialBalance) / (target - InitialBalance) * 100.0;
   if(progress < 0) progress = 0;
   if(progress > 100) progress = 100;

   string txt = "=== ЦЕНТОВЫЙ ПОРТФЕЛЬ: КОНТРОЛЛЕР ===\n" +
      "Счёт: " + IntegerToString(AccountNumber()) + "\n" +
      "Баланс: " + DoubleToString(AccountBalance(), 2) + "\n" +
      "Эквити: " + DoubleToString(AccountEquity(), 2) + "\n" +
      "Плавающая: " + DoubleToString(floating, 2) + "\n" +
      "Старт цикла: " + DoubleToString(InitialBalance, 2) + "\n" +
      "Цель (x" + DoubleToString(TargetMultiplier, 1) + "): " +
      DoubleToString(target, 2) + "\n" +
      "Прогресс к цели: " + DoubleToString(progress, 1) + "%\n" +
      "Открытых ордеров: " + IntegerToString(OrdersTotal()) + "\n" +
      "Маржа свободная: " + DoubleToString(AccountFreeMargin(), 2) + "\n" +
      "Уровень маржи: " + DoubleToString(AccountMarginLevel(), 1) + "%";
   Comment(txt);
}

//+------------------------------------------------------------------+
//| Закрытие всех ордеров портфеля                                   |
//+------------------------------------------------------------------+
void CloseAllPortfolioOrders()
{
   RefreshRates();
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES)) continue;
      int magic = OrderMagicNumber();
      if(magic < MagicFrom || magic > MagicTo) continue;

      RefreshRates();
      if(OrderType() == OP_BUY)
      {
         if(!OrderClose(OrderTicket(), OrderLots(), Bid, SlippagePoints, clrNONE))
            Print("Controller Close BUY ошибка: ", GetLastError());
      }
      else if(OrderType() == OP_SELL)
      {
         if(!OrderClose(OrderTicket(), OrderLots(), Ask, SlippagePoints, clrNONE))
            Print("Controller Close SELL ошибка: ", GetLastError());
      }
   }
}

//+------------------------------------------------------------------+
//| Отчёт по истории                                                 |
//+------------------------------------------------------------------+
void PrintReport()
{
   Print("=== ОТЧЁТ ПОРТФЕЛЯ ===");
   Print("Баланс: ", DoubleToString(AccountBalance(), 2),
         " Эквити: ", DoubleToString(AccountEquity(), 2),
         " Прибыль цикла: ", DoubleToString(AccountBalance() - InitialBalance, 2));
   Print("Действие: выведите прибыль, закройте счёт, запустите новый цикл.");
   Print("======================");
}

string BalanceKey()
{
   return "CentPool_Bal_" + IntegerToString(AccountNumber());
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
