//+------------------------------------------------------------------+
//|                                   Stage_1_Broker_Diagnostics.mq5 |
//|                     RoboForex ProCent MT5 Environment & Spec Audit |
//|                                                                  |
//|  Stage 1, v1.25: ТОЛЬКО сбор фактов. Не совершает сделок, не     |
//|  выносит PASS/FAIL. Проверку полноты и решение о Stage 1 делает |
//|  независимый валидатор (tools/validate_stage1.py).               |
//|                                                                  |
//|  Отчёт: MQL5/Files/Stage1_Report.txt (UTF-8).                    |
//|  Каждое неудачное чтение фиксируется как NOT COLLECTED с кодом   |
//|  ошибки — отсутствие данных никогда не выглядит как успех.       |
//|                                                                  |
//|  Изменения v1.25 (DEF-22..DEF-26):                               |
//|  - DEF-25: каждый обязательный параметр счёта учитывается в      |
//|    счётчиках Collected/Missing через CountField();               |
//|  - DEF-26: OrderCalcProfit проверяется на конечность и           |
//|    отрицательный знак (BUY, SL ниже входа), OrderCalcMargin —    |
//|    на конечность и > 0;                                          |
//|  - symSpecsOk учитывает errStops==0 (Stops/Freeze) (P2);         |
//|  - возраст котировки выводится как Tick Age (s) (P1).            |
//|                                                                  |
//|  Изменения v1.24 (DEF-18..DEF-21):                               |
//|  - DEF-18: Terminal Build через GetTermLong/TerminalInfoInteger; |
//|  - DEF-19: Digits/Point только при errDigits==0 && errPoint==0;  |
//|  - DEF-20: счётчики Collected/Missing по каждой группе свойств;  |
//|  - DEF-21: строгий гейт inputsOk + symSpecsOk.                   |
//|                                                                  |
//|  Изменения v1.23 (закрытие DEF-14, DEF-15):                      |
//|  - DEF-14: денежные расчёты только при errVol==0 && errTick==0   |
//|    && errDigits==0 и положительных volMin/point/tickSize/       |
//|    tickValue/contract, иначе NOT COLLECTED;                      |
//|  - DEF-15: индивидуальная обёртка ResetLastError/GetLastError    |
//|    для ВСЕХ свойств символа и ключевых параметров счёта.          |
//+------------------------------------------------------------------+
#property copyright "Portfolio Spec Stage 1"
#property version   "1.25"
#property script_show_inputs

input string InpSymbols = "EURUSD,GBPJPY,AUDCAD,AUDNZD,NZDCAD,EURCHF,USDCAD,XAUUSD"; // Инструменты портфеля через запятую
input double InpTestRisk = 5.0;    // Тестовый риск на сделку (единицы валюты счёта, см. ACCOUNT_CURRENCY)
input int    InpTestSLPoints = 200; // Тестовый SL для проверки (пунктов)

int g_writeErrors = 0;
int g_collected   = 0;
int g_missing     = 0;

// DEF-25: единый учёт полноты по каждому обязательному полю
void CountField(bool ok)
{
   if(ok) g_collected++;
   else   g_missing++;
}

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
   WriteLine(handle, "STAGE 1: ROBOFOREX PROCENT MT5 DIAGNOSTICS REPORT v1.25");
   WriteLine(handle, "Date: " + TimeToString(TimeCurrent(), TIME_DATE | TIME_MINUTES));
   WriteLine(handle, "Note: FACTS ONLY. No PASS/FAIL verdict in this report.");
   WriteLine(handle, "Validation is performed separately by validate_stage1.py.");
   WriteLine(handle, "==================================================");

   // [1] Счёт: DEF-15 — каждое свойство с индивидуальной проверкой
   string currency, broker, server;
   long login, tradeMode, marginMode, leverage, tradeAllowed, eaAllowed, soMode, termBuild;
   double balance, equity, soLevel, mcLevel;
   bool okCur = GetAccString(ACCOUNT_CURRENCY, currency);
   bool okBroker = GetAccString(ACCOUNT_COMPANY, broker);
   bool okServer = GetAccString(ACCOUNT_SERVER, server);
   bool okLogin = GetAccLong(ACCOUNT_LOGIN, login);
   bool okTradeMode = GetAccLong(ACCOUNT_TRADE_MODE, tradeMode);
   bool okMarginMode = GetAccLong(ACCOUNT_MARGIN_MODE, marginMode);
   bool okLeverage = GetAccLong(ACCOUNT_LEVERAGE, leverage);
   bool okBalance = GetAccDouble(ACCOUNT_BALANCE, balance);
   bool okEquity = GetAccDouble(ACCOUNT_EQUITY, equity);
   bool okSoMode = GetAccLong(ACCOUNT_MARGIN_SO_MODE, soMode);
   bool okSoLevel = GetAccDouble(ACCOUNT_MARGIN_SO_SO, soLevel);
   bool okMcLevel = GetAccDouble(ACCOUNT_MARGIN_SO_CALL, mcLevel);
   bool okTradeAllowed = GetAccLong(ACCOUNT_TRADE_ALLOWED, tradeAllowed);
   bool okEaAllowed = GetAccLong(ACCOUNT_TRADE_EXPERT, eaAllowed);
   bool okBuild = GetTermLong(TERMINAL_BUILD, termBuild); // DEF-18

   bool curOk = okCur && (currency != "");
   if(!curOk) currency = "NOT COLLECTED";

   // DEF-21: при неизвестном режиме уровни не форматируются
   string soLevelStr = (okSoLevel && okSoMode) ? FormatLevelByMode(soLevel, soMode, currency) : "NOT COLLECTED";
   string mcLevelStr = (okMcLevel && okSoMode) ? FormatLevelByMode(mcLevel, soMode, currency) : "NOT COLLECTED";

   WriteLine(handle, "\n[1. ACCOUNT PARAMETERS]");
   WriteLine(handle, "Broker: " + (okBroker ? broker : "NOT COLLECTED"));
   WriteLine(handle, "Server: " + (okServer ? server : "NOT COLLECTED"));
   WriteLine(handle, "Account Login: " + (okLogin ? IntegerToString(login) : "NOT COLLECTED"));
   WriteLine(handle, "Trade Mode: " + (okTradeMode ? TradeModeToString(tradeMode) : "NOT COLLECTED"));
   WriteLine(handle, "Currency: " + currency);
   WriteLine(handle, "Margin Mode: " + (okMarginMode ? MarginModeToString(marginMode) : "NOT COLLECTED"));
   WriteLine(handle, "Leverage: " + (okLeverage ? "1:" + IntegerToString(leverage) : "NOT COLLECTED"));
   WriteLine(handle, "Balance: " + (okBalance ? DoubleToString(balance, 2) : "NOT COLLECTED"));
   WriteLine(handle, "Equity: " + (okEquity ? DoubleToString(equity, 2) : "NOT COLLECTED"));
   WriteLine(handle, "Stop Out Mode: " + (okSoMode ? SoModeToString(soMode) : "NOT COLLECTED"));
   WriteLine(handle, "Stop Out Level: " + soLevelStr);
   WriteLine(handle, "Margin Call Level: " + mcLevelStr);
   WriteLine(handle, "Trade Allowed: " + (okTradeAllowed ? (tradeAllowed ? "YES" : "NO") : "NOT COLLECTED"));
   WriteLine(handle, "EA Allowed: " + (okEaAllowed ? (eaAllowed ? "YES" : "NO") : "NOT COLLECTED"));
   WriteLine(handle, "Terminal Build: " + (okBuild ? IntegerToString(termBuild) : "NOT COLLECTED"));
   WriteLine(handle, "Values above are in account currency units (" + currency + ").");

   // DEF-25: полнота по КАЖДОМУ обязательному параметру счёта
   CountField(curOk);
   CountField(okBroker && broker != "");
   CountField(okServer && server != "");
   CountField(okLogin);
   CountField(okTradeMode);
   CountField(okMarginMode);
   CountField(okLeverage);
   CountField(okBalance && MathIsValidNumber(balance));
   CountField(okEquity && MathIsValidNumber(equity));
   CountField(okSoMode);
   CountField(okSoLevel && MathIsValidNumber(soLevel));
   CountField(okMcLevel && MathIsValidNumber(mcLevel));
   CountField(okTradeAllowed);
   CountField(okEaAllowed);
   CountField(okBuild);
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

      // DEF-15: поштучная проверка ВСЕХ свойств символа
      double volMin, volMax, volStep, contract, tickSize, tickValue, point;
      double swapLong, swapShort;
      long stopsLevel, freezeLevel, digitsL, spread, fillingMode, exeMode, orderMode;
      int errVol = 0, errTick = 0, errStops = 0, errDigits = 0, errMisc = 0, errPoint = 0;
      if(!GetSymDouble(sym, SYMBOL_VOLUME_MIN, volMin)) errVol = GetLastError();
      if(!GetSymDouble(sym, SYMBOL_VOLUME_MAX, volMax)) errVol = GetLastError();
      if(!GetSymDouble(sym, SYMBOL_VOLUME_STEP, volStep)) errVol = GetLastError();
      if(!GetSymDouble(sym, SYMBOL_TRADE_CONTRACT_SIZE, contract)) errTick = GetLastError();
      if(!GetSymDouble(sym, SYMBOL_TRADE_TICK_SIZE, tickSize)) errTick = GetLastError();
      if(!GetSymDouble(sym, SYMBOL_TRADE_TICK_VALUE, tickValue)) errTick = GetLastError();
      if(!GetSymDouble(sym, SYMBOL_POINT, point)) errPoint = GetLastError(); // DEF-19
      if(!GetSymLong(sym, SYMBOL_TRADE_STOPS_LEVEL, stopsLevel)) errStops = GetLastError();
      if(!GetSymLong(sym, SYMBOL_TRADE_FREEZE_LEVEL, freezeLevel)) errStops = GetLastError();
      if(!GetSymLong(sym, SYMBOL_DIGITS, digitsL)) errDigits = GetLastError();
      if(!GetSymLong(sym, SYMBOL_SPREAD, spread)) errMisc = GetLastError();
      if(!GetSymDouble(sym, SYMBOL_SWAP_LONG, swapLong)) errMisc = GetLastError();
      if(!GetSymDouble(sym, SYMBOL_SWAP_SHORT, swapShort)) errMisc = GetLastError();
      if(!GetSymLong(sym, SYMBOL_FILLING_MODE, fillingMode)) errMisc = GetLastError();
      if(!GetSymLong(sym, SYMBOL_TRADE_EXEMODE, exeMode)) errMisc = GetLastError();
      if(!GetSymLong(sym, SYMBOL_ORDER_MODE, orderMode)) errMisc = GetLastError();
      int digits = (int)digitsL;

      // DEF-19: вывод только при обоих успешных чтениях
      if(errDigits == 0 && errPoint == 0)
      {
         WriteLine(handle, "Digits / Point: " + IntegerToString(digits) + " / " + DoubleToString(point, digits));
         g_collected++; // DEF-20
      }
      else
      {
         WriteLine(handle, "Digits / Point: NOT COLLECTED (digits err " + IntegerToString(errDigits) + ", point err " + IntegerToString(errPoint) + ")");
         g_missing++;
      }
      if(errMisc == 0)
      {
         WriteLine(handle, "Current Spread (pts): " + IntegerToString(spread));
         WriteLine(handle, "Swaps (Long / Short): " + DoubleToString(swapLong, 2) + " / " + DoubleToString(swapShort, 2));
         WriteLine(handle, "Filling Modes Bitmask: " + IntegerToString(fillingMode) + " [" + DecodeFilling(fillingMode) + "]");
         WriteLine(handle, "Execution Mode: " + ExeModeToString(exeMode));
         WriteLine(handle, "Order Modes Bitmask: " + IntegerToString(orderMode) + " [" + DecodeOrderMode(orderMode) + "]");
         g_collected++;
      }
      else
      {
         WriteLine(handle, "Spread/Swaps/Filling/ExMode/OrderMode: NOT COLLECTED (error " + IntegerToString(errMisc) + ")");
         g_missing++;
      }
      if(errVol == 0)
      {
         WriteLine(handle, "Volume Min / Step / Max: " + DoubleToString(volMin, 2) + " / " + DoubleToString(volStep, 2) + " / " + DoubleToString(volMax, 2));
         g_collected++;
      }
      else
      {
         WriteLine(handle, "Volume Min / Step / Max: NOT COLLECTED (error " + IntegerToString(errVol) + ")");
         g_missing++;
      }
      if(errTick == 0)
      {
         WriteLine(handle, "Contract Size: " + DoubleToString(contract, 2));
         WriteLine(handle, "Tick Size / Tick Value: " + DoubleToString(tickSize, digits) + " / " + DoubleToString(tickValue, 5));
         g_collected++;
      }
      else
      {
         WriteLine(handle, "Contract/Tick: NOT COLLECTED (error " + IntegerToString(errTick) + ")");
         g_missing++;
      }
      if(errStops == 0)
      {
         WriteLine(handle, "Stops Level / Freeze Level (pts): " + IntegerToString(stopsLevel) + " / " + IntegerToString(freezeLevel));
         g_collected++;
      }
      else
      {
         WriteLine(handle, "Stops Level / Freeze Level: NOT COLLECTED (error " + IntegerToString(errStops) + ")");
         g_missing++;
      }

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

      // P1: возраст котировки — информационно, расчёт не блокирует
      long tickAge = (long)(TimeCurrent() - tick.time);
      if(tickAge < 0) tickAge = 0;
      WriteLine(handle, "Tick Age (s): " + IntegerToString(tickAge) + (tickAge > 300 ? " [STALE]" : ""));

      // DEF-21: единый строгий гейт (входные параметры + спецификации)
      bool inputsOk = (MathIsValidNumber(InpTestRisk) && InpTestRisk > 0 && InpTestSLPoints > 0);
      bool symSpecsOk = (errVol == 0 && errTick == 0 && errDigits == 0 && errPoint == 0 &&
                         errStops == 0 &&
                         volMin > 0 && volStep > 0 && volMax >= volMin &&
                         point > 0 && tickSize > 0 && tickValue > 0 && contract > 0 &&
                         stopsLevel >= 0 && freezeLevel >= 0);
      if(!inputsOk)
      {
         WriteLine(handle, "Margin/Loss calc: NOT COLLECTED (invalid test inputs)");
         g_missing++;
         continue;
      }
      if(!curOk)
      {
         WriteLine(handle, "Margin/Loss calc: NOT COLLECTED (account currency unknown)");
         g_missing++;
         continue;
      }
      if(!symSpecsOk)
      {
         WriteLine(handle, "Margin/Loss calc: NOT COLLECTED (symbol properties invalid or unreadable)");
         g_missing++;
         continue;
      }

      ResetLastError();
      double marginRequired = 0.0;
      bool marginOk = OrderCalcMargin(ORDER_TYPE_BUY, sym, volMin, ask, marginRequired);
      int marginErr = GetLastError();
      // DEF-26: результат OrderCalcMargin должен быть конечным и > 0
      if(marginOk && MathIsValidNumber(marginRequired) && marginRequired > 0)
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
      // DEF-26: результат OrderCalcProfit должен быть конечным и < 0
      // (BUY со SL ниже входа => отрицательный профит)
      if(calcOk && MathIsValidNumber(profitCheck) && profitCheck < 0)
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

   Print("Диагностика Stage 1 v1.25 завершена. Отчет: MQL5\\Files\\", filename,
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

// DEF-15: обёртки чтения параметров счёта с контролем ошибки
bool GetAccString(ENUM_ACCOUNT_INFO_STRING prop, string &val)
{
   ResetLastError();
   val = AccountInfoString(prop);
   return (GetLastError() == 0 && val != "");
}

bool GetAccLong(ENUM_ACCOUNT_INFO_INTEGER prop, long &val)
{
   ResetLastError();
   val = AccountInfoInteger(prop);
   return (GetLastError() == 0);
}

bool GetAccDouble(ENUM_ACCOUNT_INFO_DOUBLE prop, double &val)
{
   ResetLastError();
   val = AccountInfoDouble(prop);
   return (GetLastError() == 0);
}

// DEF-18: обёртка TerminalInfoInteger (отдельный тип перечисления)
bool GetTermLong(ENUM_TERMINAL_INFO_INTEGER prop, long &val)
{
   ResetLastError();
   val = TerminalInfoInteger(prop);
   return (GetLastError() == 0);
}

// DEF-15: чтение double-свойства символа с контролем ошибки
bool GetSymDouble(string sym, ENUM_SYMBOL_INFO_DOUBLE prop, double &val)
{
   ResetLastError();
   val = SymbolInfoDouble(sym, prop);
   return (GetLastError() == 0);
}

// DEF-15: чтение integer-свойства символа с контролем ошибки
bool GetSymLong(string sym, ENUM_SYMBOL_INFO_INTEGER prop, long &val)
{
   ResetLastError();
   val = SymbolInfoInteger(sym, prop);
   return (GetLastError() == 0);
}

// DEF-02: форматирование уровня строго по режиму Stop Out
string FormatLevelByMode(double level, long soMode, string currency)
{
   if(soMode == ACCOUNT_STOPOUT_MODE_PERCENT)
      return DoubleToString(level, 2) + "%";
   if(soMode == ACCOUNT_STOPOUT_MODE_MONEY)
      return DoubleToString(level, 2) + " " + currency;
   return DoubleToString(level, 2);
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
   // DEF-12: официальные константы ENUM_ACCOUNT_STOPOUT_MODE
   if(mode == ACCOUNT_STOPOUT_MODE_PERCENT) return "PERCENT";
   if(mode == ACCOUNT_STOPOUT_MODE_MONEY)   return "MONEY";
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

// DEF-07: бит 0=FOK, бит 1=IOC, бит 2=BOC (SYMBOL_FILLING_BOC)
string DecodeFilling(long mask)
{
   string out = "";
   if((mask & 1) != 0) out += "FOK ";
   if((mask & 2) != 0) out += "IOC ";
   if((mask & 4) != 0) out += "BOC ";
   if(out == "") out = "default";
   return out;
}

// DEF-07: биты order mode + SL(16)/TP(32)/CLOSEBY(64)
string DecodeOrderMode(long mask)
{
   string out = "";
   if((mask & 1) != 0) out += "market ";
   if((mask & 2) != 0) out += "limit ";
   if((mask & 4) != 0) out += "stop ";
   if((mask & 8) != 0) out += "stop-limit ";
   if((mask & 16) != 0) out += "SL ";
   if((mask & 32) != 0) out += "TP ";
   if((mask & 64) != 0) out += "CLOSEBY ";
   if(out == "") out = "none";
   return out;
}

void WriteLine(int handle, string text)
{
   string line = text + "\r\n";
   uint written = FileWriteString(handle, line);
   // DEF-10: контроль полноты записи
   if(written < (uint)StringLen(line))
   {
      g_writeErrors++;
      Print("ОШИБКА записи в отчет: ", GetLastError());
   }
}
//+------------------------------------------------------------------+
