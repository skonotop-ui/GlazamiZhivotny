//+------------------------------------------------------------------+
//|                                    PortfolioController.mq5       |
//|        Контроллер портфеля центовых счетов (рубильник + отчёт)  |
//|                                                                  |
//|  Stage 2, MT5. Ставится ОДИН раз на любой график. Следит за     |
//|  эквити: при достижении цели закрывает ВСЕ позиции портфеля       |
//|  (magic 77701-77704) и выводит отчёт. Работает на Hedging и      |
//|  Netting. Filling подбирается под каждый символ при закрытии.   |
//+------------------------------------------------------------------+
#property strict
#property version   "2.00"
#property description "MT5 portfolio equity-target controller and dashboard"

#include <Trade\Trade.mqh>
CTrade trade;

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
   trade.SetDeviationInPoints(SlippagePoints);
   InitialBalance = LoadInitialBalance();
   if(InitialBalance <= 0)
   {
      InitialBalance = AccountInfoDouble(ACCOUNT_BALANCE);
      SaveInitialBalance(InitialBalance);
   }
   Print("PortfolioController (MT5) запущен. Account=", AccountInfoInteger(ACCOUNT_LOGIN),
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

   if(AccountInfoDouble(ACCOUNT_EQUITY) >= target)
   {
      TargetReached = true;
      Print("ПОРТФЕЛЬ: ЦЕЛЬ ДОСТИГНУТА! Эквити=", DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2),
            " Target=", DoubleToString(target, 2));
      Alert("PortfolioController: цель разгона достигнута! Эквити=",
            DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2));
      if(CloseAllOnTarget) CloseAllPortfolioPositions();
      PrintReport();
   }
}

//+------------------------------------------------------------------+
void DrawDashboard(double target)
{
   double balance = AccountInfoDouble(ACCOUNT_BALANCE);
   double equity  = AccountInfoDouble(ACCOUNT_EQUITY);
   double floating = equity - balance;
   double progress = 0;
   if(target > InitialBalance)
      progress = (equity - InitialBalance) / (target - InitialBalance) * 100.0;
   if(progress < 0) progress = 0;
   if(progress > 100) progress = 100;

   string txt = "=== ЦЕНТОВЫЙ ПОРТФЕЛЬ: КОНТРОЛЛЕР (MT5) ===\n" +
      "Счёт: " + IntegerToString(AccountInfoInteger(ACCOUNT_LOGIN)) + "\n" +
      "Баланс: " + DoubleToString(balance, 2) + "\n" +
      "Эквити: " + DoubleToString(equity, 2) + "\n" +
      "Плавающая: " + DoubleToString(floating, 2) + "\n" +
      "Старт цикла: " + DoubleToString(InitialBalance, 2) + "\n" +
      "Цель (x" + DoubleToString(TargetMultiplier, 1) + "): " +
      DoubleToString(target, 2) + "\n" +
      "Прогресс к цели: " + DoubleToString(progress, 1) + "%\n" +
      "Открытых позиций: " + IntegerToString(PositionsTotal()) + "\n" +
      "Маржа свободная: " + DoubleToString(AccountInfoDouble(ACCOUNT_MARGIN_FREE), 2) + "\n" +
      "Уровень маржи: " + DoubleToString(AccountInfoDouble(ACCOUNT_MARGIN_LEVEL), 1) + "%";
   Comment(txt);
}

//+------------------------------------------------------------------+
void CloseAllPortfolioPositions()
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong posTicket = PositionGetTicket(i);
      if(posTicket == 0) continue;
      int magic = (int)PositionGetInteger(POSITION_MAGIC);
      if(magic < MagicFrom || magic > MagicTo) continue;
      trade.SetTypeFillingBySymbol(PositionGetString(POSITION_SYMBOL));
      if(!trade.PositionClose(posTicket))
         Print("Controller Close ошибка: ", trade.ResultRetcodeDescription());
   }
}

//+------------------------------------------------------------------+
void PrintReport()
{
   Print("=== ОТЧЁТ ПОРТФЕЛЯ ===");
   Print("Баланс: ", DoubleToString(AccountInfoDouble(ACCOUNT_BALANCE), 2),
         " Эквити: ", DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2),
         " Прибыль цикла: ", DoubleToString(AccountInfoDouble(ACCOUNT_BALANCE) - InitialBalance, 2));
   Print("Действие: выведите прибыль, закройте счёт, запустите новый цикл.");
   Print("======================");
}

string BalanceKey()
{
   return "CentPool_Bal_" + IntegerToString(AccountInfoInteger(ACCOUNT_LOGIN));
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
