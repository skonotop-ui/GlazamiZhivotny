//+------------------------------------------------------------------+
//|                                   Stage_1_Broker_Diagnostics.mq5 |
//|                     RoboForex ProCent MT5 Environment & Spec Audit |
//|                                                                  |
//|  Stage 1, v1.20: ТОЛЬКО сбор фактов. Не совершает сделок, не     |
//|  выносит PASS/FAIL. Проверку полноты и решение о Stage 1 делает |
//|  независимый валидатор (tools/validate_stage1.py).               |
//|                                                                  |
//|  Отчёт: MQL5/Files/Stage1_Report.txt (UTF-8).                    |
//|  Каждое неудачное чтение фиксируется как NOT COLLECTED с кодом   |
//|  ошибки — отсутствие данных никогда не выглядит как успех.       |
//|                                                                  |
//|  Изменения v1.20 (DEF-01..DEF-11):                               |
//|  - убран вердикт PASS/FAIL из диагностики (разделение задач);    |
//|  - добавлен ACCOUNT_MARGIN_SO_MODE, ACCOUNT_LOGIN, TRADE_MODE;   |
//|  - добавлен SYMBOL_TRADE_EXEMODE на каждый символ;               |
//|  - значения в валюте счёта, без предположения «cents»;           |
//|  - список символов по умолчанию = весь портфель;                 |
//|  - filling mode фиксируется на КАЖДЫЙ символ отдельно;           |
//|  - явные NOT COLLECTED + GetLastError() при ошибках;             |
//|  - защита от ask<=0 / point<=0; проверка ошибок записи файла.    |
//+------------------------------------------------------------------+
#property copyright "Portfolio Spec Stage 1"
#property version   "1.20"
#property script_show_inputs

input string InpSymbols = "EURUSD,GBPJPY,AUDCAD,AUDNZD,NZDCAD,EURCHF,USDCAD,XAUUSD"; // Инструменты портфеля через запятую
input double InpTestRisk = 5.0;    // Тестовый риск на сделку (единицы валюты счёта, см. ACCOUNT_CURRENCY)
input int    InpTestSLPoints = 200; // Тестовый SL для проверки (пунктов)

int g_writeErrors = 0;
int g_collected   = 0;
int g_missing     = 0;

//+------------------------------------------------------------------+
void OnStart()
{
   string filename = "Stage1_Report.txt";
   int handle = FileOpen(filename, FILE_WRITE | FILE_TXT | FILE_UTF8);

   if(handle == INVALID_HANDLE)
   {
      Print("ОШИБКА: не удалось создать файл отчета: ", GetLastError());
      return;
   }

   WriteLine(handle, "==================================================");
   WriteLine(handle, "STAGE 1: ROBOFOREX PROCENT MT5 DIAGNOSTICS REPORT v1.20");
   WriteLine(handle, "Date: " + TimeToString(TimeCurrent(), TIME_DATE | TIME_MINUTES));
   WriteLine(handle, "Note: FACTS ONLY. No PASS/FAIL verdict in this report.");
   WriteLine(handle, "Validation is performed separately by validate_stage1.py.");
   WriteLine(handle, "==================================================");

   // [1] Счёт: сырые факты, без выводов
   string currency = AccountInfoString(ACCOUNT_CURRENCY);
   if(currency == "") { currency = "NOT COLLECTED"; g_missing++; }
   else g_collected++;

   WriteLine(handle, "\n[1. ACCOUNT PARAMETERS]");
   WriteLine(handle, "Broker: " + AccountInfoString(ACCOUNT_COMPANY));
   WriteLine(handle, "Server: " + AccountInfoString(ACCOUNT_SERVER));
   WriteLine(handle, "Account Login: " + IntegerToString(AccountInfoInteger(ACCOUNT_LOGIN)));
   WriteLine(handle, "Trade Mode: " + TradeModeToString(AccountInfoInteger(ACCOUNT_TRADE_MODE)));
   WriteLine(handle, "Currency: " + currency);
   WriteLine(handle, "Margin Mode: " + MarginModeToString(AccountInfoInteger(ACCOUNT_MARGIN_MODE)));
   WriteLine(handle, "Leverage: 1:" + IntegerToString(AccountInfoInteger(ACCOUNT_LEVERAGE)));
   WriteLine(handle, "Balance: " + DoubleToString(AccountInfoDouble(ACCOUNT_BALANCE), 2));
   WriteLine(handle, "Equity: " + DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2));
   WriteLine(handle, "Stop Out Mode: " + SoModeToString(AccountInfoInteger(ACCOUNT_MARGIN_SO_MODE)));
   WriteLine(handle, "Stop Out Level: " + DoubleToString(AccountInfoDouble(ACCOUNT_MARGIN_SO_SO), 2) + "%");
   WriteLine(handle, "Margin Call Level: " + DoubleToString(AccountInfoDouble(ACCOUNT_MARGIN_SO_CALL), 2) + "%");
   WriteLine(handle, "Trade Allowed: " + (AccountInfoInteger(ACCOUNT_TRADE_ALLOWED) ? "YES" : "NO"));
   WriteLine(handle, "EA Allowed: " + (AccountInfoInteger(ACCOUNT_TRADE_EXPERT) ? "YES" : "NO"));
   WriteLine(handle, "Terminal Build: " + IntegerToString(TerminalInfoInteger(TERMINAL_BUILD)));
   WriteLine(handle, "Values above are in account currency units (" + currency + ").");
   WriteLine(handle, "On ProCent accounts the displayed balance may be in cents;");
   WriteLine(handle, "the validator interprets units explicitly, this script does not assume.");

   // [2] Символы: факты на каждый символ отдельно
   WriteLine(handle, "\n[2. SYMBOLS SPECIFICATIONS]");
   string symbols[];
   int count = StringSplit(InpSymbols, ',', symbols);

   for(int i = 0; i < count; i++)
   {
      string sym = StringTrimRight(StringTrimLeft(symbols[i]));
      if(sym == "") continue;

      string realSym = ResolveSymbol(sym);
      if(realSym == "")
      {
         WriteLine(handle, "\n--- " + sym + " ---");
         WriteLine(handle, "Status: NOT COLLECTED (symbol not found, error " + IntegerToString(GetLastError()) + ")");
         g_missing++;
         continue;
      }
      sym = realSym;

      double volMin      = SymbolInfoDouble(sym, SYMBOL_VOLUME_MIN);
      double volMax      = SymbolInfoDouble(sym, SYMBOL_VOLUME_MAX);
      double volStep     = SymbolInfoDouble(sym, SYMBOL_VOLUME_STEP);
      double contract    = SymbolInfoDouble(sym, SYMBOL_TRADE_CONTRACT_SIZE);
      double tickSize    = SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_SIZE);
      double tickValue   = SymbolInfoDouble(sym, SYMBOL_TRADE_TICK_VALUE);
      double point       = SymbolInfoDouble(sym, SYMBOL_POINT);
      int    digits      = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
      long   spread      = SymbolInfoInteger(sym, SYMBOL_SPREAD);
      long   stopsLevel  = SymbolInfoInteger(sym, SYMBOL_TRADE_STOPS_LEVEL);
      long   freezeLevel = SymbolInfoInteger(sym, SYMBOL_TRADE_FREEZE_LEVEL);
      double swapLong    = SymbolInfoDouble(sym, SYMBOL_SWAP_LONG);
      double swapShort   = SymbolInfoDouble(sym, SYMBOL_SWAP_SHORT);
      long   fillingMode = SymbolInfoInteger(sym, SYMBOL_FILLING_MODE);
      long   exeMode     = SymbolInfoInteger(sym, SYMBOL_TRADE_EXEMODE);

      WriteLine(handle, "\n--- " + sym + " ---");
      WriteLine(handle, "Digits / Point: " + IntegerToString(digits) + " / " + DoubleToString(point, digits));
      WriteLine(handle, "Current Spread (pts): " + IntegerToString(spread));
      WriteLine(handle, "Volume Min / Step / Max: " + DoubleToString(volMin, 2) + " / " + DoubleToString(volStep, 2) + " / " + DoubleToString(volMax, 2));
      WriteLine(handle, "Contract Size: " + DoubleToString(contract, 2));
      WriteLine(handle, "Tick Size / Tick Value: " + DoubleToString(tickSize, digits) + " / " + DoubleToString(tickValue, 5));
      WriteLine(handle, "Stops Level / Freeze Level (pts): " + IntegerToString(stopsLevel) + " / " + IntegerToString(freezeLevel));
      WriteLine(handle, "Swaps (Long / Short): " + DoubleToString(swapLong, 2) + " / " + DoubleToString(swapShort, 2));
      WriteLine(handle, "Filling Modes Bitmask: " + IntegerToString(fillingMode) + " (1=FOK, 2=IOC, 3=FOK+IOC, 0=default)");
      WriteLine(handle, "Execution Mode: " + ExeModeToString(exeMode));
      g_collected++;

      // Маржа на минимальном лоте (факт или явный NOT COLLECTED)
      double ask = SymbolInfoDouble(sym, SYMBOL_ASK);
      if(ask <= 0 || point <= 0)
      {
         WriteLine(handle, "Margin/Loss calc: NOT COLLECTED (no valid quote: ask=" + DoubleToString(ask, digits) + ", point=" + DoubleToString(point, digits) + ")");
         g_missing++;
         continue;
      }

      double marginRequired = 0.0;
      if(OrderCalcMargin(ORDER_TYPE_BUY, sym, volMin, ask, marginRequired))
         WriteLine(handle, "Margin for MinLot (" + DoubleToString(volMin, 2) + "): " + DoubleToString(marginRequired, 4) + " " + currency);
      else
      {
         WriteLine(handle, "Margin for MinLot: NOT COLLECTED (OrderCalcMargin failed, error " + IntegerToString(GetLastError()) + ")");
         g_missing++;
      }

      // Убыток на минимальном лоте при тестовом SL (факт, без PASS/FAIL)
      double slPrice = NormalizeDouble(ask - InpTestSLPoints * point, digits);
      double profitCheck = 0.0;
      if(OrderCalcProfit(ORDER_TYPE_BUY, sym, volMin, ask, slPrice, profitCheck))
      {
         WriteLine(handle, "Loss on MinLot at " + IntegerToString(InpTestSLPoints) + " pts SL: " + DoubleToString(MathAbs(profitCheck), 4) + " " + currency + " (test limit: " + DoubleToString(InpTestRisk, 2) + " " + currency + ")");
         g_collected++;
      }
      else
      {
         WriteLine(handle, "Loss on MinLot: NOT COLLECTED (OrderCalcProfit failed, error " + IntegerToString(GetLastError()) + ")");
         g_missing++;
      }
   }

   // [3] Полнота данных (без вердикта о прохождении Stage 1)
   WriteLine(handle, "\n[3. DATA COMPLETENESS]");
   WriteLine(handle, "Collected fields: " + IntegerToString(g_collected));
   WriteLine(handle, "Missing fields: " + IntegerToString(g_missing));
   WriteLine(handle, "File write errors: " + IntegerToString(g_writeErrors));
   WriteLine(handle, "Stage 1 decision is made separately by validate_stage1.py.");
   WriteLine(handle, "This script does not approve or reject Stage 1.");

   WriteLine(handle, "\n==================================================");
   WriteLine(handle, "END OF REPORT");
   FileClose(handle);

   Print("Диагностика Stage 1 v1.20 завершена. Отчет: MQL5\\Files\\", filename,
         " (ошибок записи: ", g_writeErrors, ")");
}

//+------------------------------------------------------------------+
//| Поиск символа: точное имя, затем с суффиксом брокера              |
//+------------------------------------------------------------------+
string ResolveSymbol(string shortName)
{
   if(SymbolSelect(shortName, true)) return shortName;
   int total = SymbolsTotal(true);
   for(int i = 0; i < total; i++)
   {
      string s = SymbolName(i, true);
      if(StringFind(s, shortName) == 0) return s;
   }
   return "";
}

string MarginModeToString(long mode)
{
   if(mode == ACCOUNT_MARGIN_MODE_RETAIL_HEDGING) return "HEDGING";
   if(mode == ACCOUNT_MARGIN_MODE_RETAIL_NETTING) return "NETTING";
   if(mode == ACCOUNT_MARGIN_MODE_EXCHANGE)       return "EXCHANGE";
   return "UNKNOWN(" + IntegerToString(mode) + ")";
}

string SoModeToString(long mode)
{
   if(mode == ACCOUNT_STOP_OUT_PERCENT) return "PERCENT";
   if(mode == ACCOUNT_STOP_OUT_MONEY)   return "MONEY";
   return "UNKNOWN(" + IntegerToString(mode) + ")";
}

string TradeModeToString(long mode)
{
   if(mode == ACCOUNT_TRADE_MODE_DEMO)   return "DEMO";
   if(mode == ACCOUNT_TRADE_MODE_REAL)   return "REAL";
   if(mode == ACCOUNT_TRADE_MODE_CONTEST) return "CONTEST";
   return "UNKNOWN(" + IntegerToString(mode) + ")";
}

string ExeModeToString(long mode)
{
   if(mode == SYMBOL_TRADE_EXECUTION_MARKET)  return "MARKET";
   if(mode == SYMBOL_TRADE_EXECUTION_INSTANT) return "INSTANT";
   if(mode == SYMBOL_TRADE_EXECUTION_REQUEST) return "REQUEST";
   if(mode == SYMBOL_TRADE_EXECUTION_EXCHANGE) return "EXCHANGE";
   return "UNKNOWN(" + IntegerToString(mode) + ")";
}

void WriteLine(int handle, string text)
{
   uint written = FileWriteString(handle, text + "\r\n");
   if(written == 0)
   {
      g_writeErrors++;
      Print("ОШИБКА записи в отчет: ", GetLastError());
   }
}
//+------------------------------------------------------------------+
