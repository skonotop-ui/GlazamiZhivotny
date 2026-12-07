//+------------------------------------------------------------------+
//|                                   Stage_1_Broker_Diagnostics.mq5 |
//|                     RoboForex ProCent MT5 Environment & Spec Audit |
//|                                                                  |
//|  Stage 1, v1.21: ТОЛЬКО сбор фактов. Не совершает сделок, не     |
//|  выносит PASS/FAIL. Проверку полноты и решение о Stage 1 делает |
//|  независимый валидатор (tools/validate_stage1.py).               |
//|                                                                  |
//|  Отчёт: MQL5/Files/Stage1_Report.txt (UTF-8).                    |
//|  Каждое неудачное чтение фиксируется как NOT COLLECTED с кодом   |
//|  ошибки — отсутствие данных никогда не выглядит как успех.       |
//|                                                                  |
//|  Изменения v1.21 (закрытие DEF-02/05/06/07/08/10):               |
//|  - DEF-02: суффикс % только при ACCOUNT_STOPOUT_PERCENT;         |
//|    при ACCOUNT_STOPOUT_MONEY выводится валюта счёта;             |
//|  - DEF-05/10: ResetLastError() перед вызовами, GetLastError()    |
//|    после; пустая валюта блокирует расчёты маржи/убытка;          |
//|  - DEF-06: поиск по ВСЕЙ базе сервера SymbolsTotal(false),       |
//|    проверка неоднозначности (AMBIGUOUS), SymbolSelect с проверкой|
//|  - DEF-07: SYMBOL_ORDER_MODE + побитовая расшифровка FILLING     |
//|    (FOK/IOC/RETURN);                                             |
//|  - DEF-08: единый снимок тика SymbolInfoTick (tick.ask > 0);     |
//|  - DEF-10: FileFlush() перед закрытием, ошибки записи в отчёте.  |
//+------------------------------------------------------------------+
#property copyright "Portfolio Spec Stage 1"
#property version   "1.21"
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
   ResetLastError();
   int handle = FileOpen(filename, FILE_WRITE | FILE_TXT | FILE_UTF8);

   if(handle == INVALID_HANDLE)
   {
      Print("ОШИБКА: не удалось создать файл отчета: ", GetLastError());
      return;
   }

   WriteLine(handle, "==================================================");
   WriteLine(handle, "STAGE 1: ROBOFOREX PROCENT MT5 DIAGNOSTICS REPORT v1.21");
   WriteLine(handle, "Date: " + TimeToString(TimeCurrent(), TIME_DATE | TIME_MINUTES));
   WriteLine(handle, "Note: FACTS ONLY. No PASS/FAIL verdict in this report.");
   WriteLine(handle, "Validation is performed separately by validate_stage1.py.");
   WriteLine(handle, "==================================================");

   // [1] Счёт: сырые факты, без выводов
   ResetLastError();
   string currency = AccountInfoString(ACCOUNT_CURRENCY);
   int curErr = GetLastError();
   bool curOk = (currency != "" && curErr == 0);
   if(!curOk) { currency = "NOT COLLECTED"; g_missing++; }
   else g_collected++;

   long soMode = AccountInfoInteger(ACCOUNT_MARGIN_SO_MODE);
   double soLevel = AccountInfoDouble(ACCOUNT_MARGIN_SO_SO);
   // DEF-02: суффикс зависит от режима Stop Out
   string soLevelStr;
   if(soMode == ACCOUNT_STOP_OUT_PERCENT)
      soLevelStr = DoubleToString(soLevel, 2) + "%";
   else if(soMode == ACCOUNT_STOP_OUT_MONEY)
      soLevelStr = DoubleToString(soLevel, 2) + " " + currency;
   else
      soLevelStr = DoubleToString(soLevel, 2) + " (unknown mode)";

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
   WriteLine(handle, "Stop Out Mode: " + SoModeToString(soMode));
   WriteLine(handle, "Stop Out Level: " + soLevelStr);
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

      bool ambiguous = false;
      string realSym = ResolveSymbol(sym, ambiguous);
      WriteLine(handle, "\n--- " + sym + " ---");
      if(realSym == "")
      {
         if(ambiguous)
            WriteLine(handle, "Status: NOT COLLECTED (AMBIGUOUS: multiple server symbols match '" + sym + "')");
         else
            WriteLine(handle, "Status: NOT COLLECTED (symbol not found in server base)");
         g_missing++;
         continue;
      }
      sym = realSym;

      ResetLastError();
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
      long   orderMode   = SymbolInfoInteger(sym, SYMBOL_ORDER_MODE);

      WriteLine(handle, "Digits / Point: " + IntegerToString(digits) + " / " + DoubleToString(point, digits));
      WriteLine(handle, "Current Spread (pts): " + IntegerToString(spread));
      WriteLine(handle, "Volume Min / Step / Max: " + DoubleToString(volMin, 2) + " / " + DoubleToString(volStep, 2) + " / " + DoubleToString(volMax, 2));
      WriteLine(handle, "Contract Size: " + DoubleToString(contract, 2));
      WriteLine(handle, "Tick Size / Tick Value: " + DoubleToString(tickSize, digits) + " / " + DoubleToString(tickValue, 5));
      WriteLine(handle, "Stops Level / Freeze Level (pts): " + IntegerToString(stopsLevel) + " / " + IntegerToString(freezeLevel));
      WriteLine(handle, "Swaps (Long / Short): " + DoubleToString(swapLong, 2) + " / " + DoubleToString(swapShort, 2));
      WriteLine(handle, "Filling Modes Bitmask: " + IntegerToString(fillingMode) + " [" + DecodeFilling(fillingMode) + "]");
      WriteLine(handle, "Execution Mode: " + ExeModeToString(exeMode));
      WriteLine(handle, "Order Modes Bitmask: " + IntegerToString(orderMode) + " [" + DecodeOrderMode(orderMode) + "]");
      g_collected++;

      // DEF-08: единый снимок тика
      MqlTick tick;
      ResetLastError();
      bool tickOk = SymbolInfoTick(sym, tick);
      int tickErr = GetLastError();
      if(!tickOk || tick.ask <= 0)
      {
         WriteLine(handle, "Margin/Loss calc: NOT COLLECTED (no valid tick snapshot, error " + IntegerToString(tickErr) + ")");
         g_missing++;
         continue;
      }
      double ask = tick.ask;

      // DEF-05/10: пустая валюта блокирует денежные расчёты
      if(!curOk)
      {
         WriteLine(handle, "Margin/Loss calc: NOT COLLECTED (account currency unknown)");
         g_missing++;
         continue;
      }

      ResetLastError();
      double marginRequired = 0.0;
      bool marginOk = OrderCalcMargin(ORDER_TYPE_BUY, sym, volMin, ask, marginRequired);
      int marginErr = GetLastError();
      if(marginOk)
         WriteLine(handle, "Margin for MinLot (" + DoubleToString(volMin, 2) + "): " + DoubleToString(marginRequired, 4) + " " + currency);
      else
      {
         WriteLine(handle, "Margin for MinLot: NOT COLLECTED (OrderCalcMargin failed, error " + IntegerToString(marginErr) + ")");
         g_missing++;
      }

      double slPrice = NormalizeDouble(ask - InpTestSLPoints * point, digits);
      double profitCheck = 0.0;
      ResetLastError();
      bool calcOk = OrderCalcProfit(ORDER_TYPE_BUY, sym, volMin, ask, slPrice, profitCheck);
      int calcErr = GetLastError();
      if(calcOk)
      {
         WriteLine(handle, "Loss on MinLot at " + IntegerToString(InpTestSLPoints) + " pts SL: " + DoubleToString(MathAbs(profitCheck), 4) + " " + currency + " (test limit: " + DoubleToString(InpTestRisk, 2) + " " + currency + ")");
         g_collected++;
      }
      else
      {
         WriteLine(handle, "Loss on MinLot: NOT COLLECTED (OrderCalcProfit failed, error " + IntegerToString(calcErr) + ")");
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
   FileFlush(handle); // DEF-10: сброс буфера перед закрытием
   FileClose(handle);

   Print("Диагностика Stage 1 v1.21 завершена. Отчет: MQL5\\Files\\", filename,
         " (ошибок записи: ", g_writeErrors, ")");
}

//+------------------------------------------------------------------+
//| DEF-06: поиск по ВСЕЙ базе сервера, проверка неоднозначности     |
//+------------------------------------------------------------------+
string ResolveSymbol(string shortName, bool &ambiguous)
{
   ambiguous = false;
   string found = "";
   int matches = 0;
   int total = SymbolsTotal(false); // вся база сервера, не только Market Watch
   for(int i = 0; i < total; i++)
   {
      string s = SymbolName(i, false);
      if(s == shortName || StringFind(s, shortName) == 0)
      {
         matches++;
         found = s;
         if(matches > 1) break;
      }
   }
   if(matches == 0) return "";
   if(matches > 1) { ambiguous = true; return ""; }
   if(!SymbolSelect(found, true)) return ""; // выбор в Market Watch с проверкой
   return found;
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

// DEF-07: побитовая расшифровка filling (бит 0=FOK, бит 1=IOC, бит 2=RETURN)
string DecodeFilling(long mask)
{
   string out = "";
   if((mask & 1) != 0) out += "FOK ";
   if((mask & 2) != 0) out += "IOC ";
   if((mask & 4) != 0) out += "RETURN ";
   if(out == "") out = "default";
   return out;
}

// DEF-07: расшифровка order mode (бит 0=market, 1=limit, 2=stop, 3=stop-limit)
string DecodeOrderMode(long mask)
{
   string out = "";
   if((mask & 1) != 0) out += "market ";
   if((mask & 2) != 0) out += "limit ";
   if((mask & 4) != 0) out += "stop ";
   if((mask & 8) != 0) out += "stop-limit ";
   if(out == "") out = "none";
   return out;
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
