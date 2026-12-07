//+------------------------------------------------------------------+
//|                                   Stage_1_Broker_Diagnostics.mq5 |
//|                     RoboForex ProCent MT5 Environment & Spec Audit |
//|                                                                  |
//|  Stage 1: не совершает сделок. Собирает параметры счёта и         |
//|  символов, проверяет риск на минимальном лоте через              |
//|  OrderCalcProfit и сохраняет отчёт в MQL5/Files/Stage1_Report.txt|
//|                                                                  |
//|  Исправления относительно исходной версии:                       |
//|  - StringTrimLeft/Right присваиваются (в MQL5 они возвращают     |
//|    строку, а не меняют аргумент на месте);                       |
//|  - FILE_UTF8 вместо FILE_ANSI (кириллица в отчёте);              |
//|  - поиск символа с суффиксом брокера (EURUSD.pro, EURUSDm и т.п.)|
//|  - блок вердикта в конце отчёта (Hedging/Netting, filling, риск)|
//+------------------------------------------------------------------+
#property copyright "Portfolio Spec Stage 1"
#property version   "1.10"
#property script_show_inputs

input string InpSymbols = "EURUSD,GBPJPY,AUDCAD,XAUUSD"; // Инструменты через запятую
input double InpTestRiskCents = 5.0;                     // Тестовый риск на сделку (центов)
input int    InpTestSLPoints  = 200;                     // Тестовый SL для проверки (пунктов)

string g_marginModeStr = "";
long   g_fillingMode   = 0;
bool   g_xauRiskFail   = false;

//+------------------------------------------------------------------+
void OnStart()
{
   string filename = "Stage1_Report.txt";
   int handle = FileOpen(filename, FILE_WRITE | FILE_TXT | FILE_UTF8);

   if(handle == INVALID_HANDLE)
   {
      Print("Ошибка создания файла отчета: ", GetLastError());
      return;
   }

   WriteLine(handle, "==================================================");
   WriteLine(handle, "STAGE 1: ROBOFOREX PROCENT MT5 DIAGNOSTICS REPORT");
   WriteLine(handle, "Date: " + TimeToString(TimeCurrent(), TIME_DATE | TIME_MINUTES));
   WriteLine(handle, "==================================================");

   // 1. Аудит аккаунта
   long marginMode = AccountInfoInteger(ACCOUNT_MARGIN_MODE);
   g_marginModeStr = (marginMode == ACCOUNT_MARGIN_MODE_RETAIL_HEDGING) ? "HEDGING" :
                     (marginMode == ACCOUNT_MARGIN_MODE_RETAIL_NETTING) ? "NETTING" : "EXCHANGE";

   WriteLine(handle, "\n[1. ACCOUNT PARAMETERS]");
   WriteLine(handle, "Broker: " + AccountInfoString(ACCOUNT_COMPANY));
   WriteLine(handle, "Server: " + AccountInfoString(ACCOUNT_SERVER));
   WriteLine(handle, "Currency: " + AccountInfoString(ACCOUNT_CURRENCY));
   WriteLine(handle, "Margin Mode: " + g_marginModeStr + " (Критично для пирамидинга/сеток!)");
   WriteLine(handle, "Leverage: 1:" + IntegerToString(AccountInfoInteger(ACCOUNT_LEVERAGE)));
   WriteLine(handle, "Balance: " + DoubleToString(AccountInfoDouble(ACCOUNT_BALANCE), 2));
   WriteLine(handle, "Equity: " + DoubleToString(AccountInfoDouble(ACCOUNT_EQUITY), 2));
   WriteLine(handle, "Stop Out Level: " + DoubleToString(AccountInfoDouble(ACCOUNT_MARGIN_SO_SO), 2) + "%");
   WriteLine(handle, "Margin Call Level: " + DoubleToString(AccountInfoDouble(ACCOUNT_MARGIN_SO_CALL), 2) + "%");
   WriteLine(handle, "Trade Allowed: " + (AccountInfoInteger(ACCOUNT_TRADE_ALLOWED) ? "YES" : "NO"));
   WriteLine(handle, "EA Allowed: " + (AccountInfoInteger(ACCOUNT_TRADE_EXPERT) ? "YES" : "NO"));

   // 2. Аудит символов
   WriteLine(handle, "\n[2. SYMBOLS SPECIFICATIONS & RISK CHECK]");
   string symbols[];
   int count = StringSplit(InpSymbols, ',', symbols);

   for(int i = 0; i < count; i++)
   {
      string sym = StringTrimRight(StringTrimLeft(symbols[i]));
      if(sym == "") continue;

      string realSym = ResolveSymbol(sym);
      if(realSym == "")
      {
         WriteLine(handle, "\nSymbol: " + sym + " -> ОШИБКА: символ не найден (ни точное имя, ни с суффиксом брокера).");
         continue;
      }
      if(realSym != sym)
         WriteLine(handle, "\nПримечание: '" + sym + "' найден как '" + realSym + "' (суффикс брокера).");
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
      g_fillingMode = fillingMode;

      double ask = SymbolInfoDouble(sym, SYMBOL_ASK);
      double slPrice = NormalizeDouble(ask - InpTestSLPoints * point, digits);
      double profitCheck = 0.0;
      bool calcOk = OrderCalcProfit(ORDER_TYPE_BUY, sym, volMin, ask, slPrice, profitCheck);

      double marginRequired = 0.0;
      bool marginOk = OrderCalcMargin(ORDER_TYPE_BUY, sym, volMin, ask, marginRequired);

      WriteLine(handle, "\n--- " + sym + " ---");
      WriteLine(handle, "Digits / Point: " + IntegerToString(digits) + " / " + DoubleToString(point, digits));
      WriteLine(handle, "Current Spread (pts): " + IntegerToString(spread));
      WriteLine(handle, "Volume Min / Step / Max: " + DoubleToString(volMin, 2) + " / " + DoubleToString(volStep, 2) + " / " + DoubleToString(volMax, 2));
      WriteLine(handle, "Contract Size: " + DoubleToString(contract, 2));
      WriteLine(handle, "Tick Size / Tick Value: " + DoubleToString(tickSize, digits) + " / " + DoubleToString(tickValue, 5));
      WriteLine(handle, "Stops Level / Freeze Level (pts): " + IntegerToString(stopsLevel) + " / " + IntegerToString(freezeLevel));
      WriteLine(handle, "Swaps (Long / Short): " + DoubleToString(swapLong, 2) + " / " + DoubleToString(swapShort, 2));
      WriteLine(handle, "Filling Modes Bitmask: " + IntegerToString(fillingMode) + " (1=FOK, 2=IOC, 3=FOK+IOC)");

      if(marginOk)
         WriteLine(handle, "Margin for MinLot (" + DoubleToString(volMin, 2) + "): " + DoubleToString(marginRequired, 4) + " cents");

      if(calcOk)
      {
         double absLoss = MathAbs(profitCheck);
         string riskStatus = (absLoss <= InpTestRiskCents) ? "PASS (<= " + DoubleToString(InpTestRiskCents, 2) + ")" : "FAIL (> " + DoubleToString(InpTestRiskCents, 2) + " - TOO EXPENSIVE)";
         WriteLine(handle, "Loss on MinLot at " + IntegerToString(InpTestSLPoints) + " pts SL: " + DoubleToString(absLoss, 4) + " cents -> " + riskStatus);
         if(StringFind(sym, "XAUUSD") == 0 && absLoss > InpTestRiskCents)
            g_xauRiskFail = true;
      }
   }

   // 3. Вердикт Stage 1
   WriteLine(handle, "\n[3. STAGE 1 VERDICT]");
   if(g_marginModeStr == "HEDGING")
      WriteLine(handle, "Margin Mode: HEDGING — OK для пирамидинга и сеток (EA-01, EA-02).");
   else if(g_marginModeStr == "NETTING")
      WriteLine(handle, "Margin Mode: NETTING — EA-01/EA-02 заблокируются (нужен Hedging). EA-03/EA-04 (1 позиция) работают.");
   else
      WriteLine(handle, "Margin Mode: EXCHANGE/неизвестный — уточните у брокера.");

   string fillStr = "Filling: bitmask=" + IntegerToString(g_fillingMode);
   if(g_fillingMode == 1)      fillStr += " (только FOK)";
   else if(g_fillingMode == 2) fillStr += " (только IOC)";
   else if(g_fillingMode == 3) fillStr += " (FOK и IOC разрешены)";
   else                        fillStr += " (0 = по умолчанию сервера)";
   WriteLine(handle, fillStr + " — EA используют trade.SetTypeFillingBySymbol(), ручная настройка не нужна.");

   if(g_xauRiskFail)
      WriteLine(handle, "XAUUSD: риск на мин. лоте превышает лимит — для золота сужайте SL (пункты) или повышайте RiskPercent. См. пресеты MQL5/Presets/XAUUSD_*.set.");
   else
      WriteLine(handle, "XAUUSD: риск на мин. лоте в пределах лимита.");

   WriteLine(handle, "\n==================================================");
   WriteLine(handle, "END OF REPORT");
   FileClose(handle);

   Print("Диагностика Stage 1 завершена. Отчет сохранен в MQL5\\Files\\", filename);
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

void WriteLine(int handle, string text)
{
   FileWriteString(handle, text + "\r\n");
}
//+------------------------------------------------------------------+
