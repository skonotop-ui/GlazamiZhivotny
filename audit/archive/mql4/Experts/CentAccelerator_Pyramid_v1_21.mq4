//+------------------------------------------------------------------+
//| CentAccelerator_Pyramid.mq4                                      |
//| State-and-persistence revision based on v1.20                    |
//| Scope: N-07a, N-07b, N-07c, N-08 only.                           |
//| P-01..P-04 from v1.20 are carried over unchanged.                |
//|                                                                  |
//| N-07a: failed CLOSING write blocks new entries, state held.      |
//| N-07b: a failed LOCKED write leaves CLOSING on disk, so a        |
//|        restart resumes closing, not trading; the write is        |
//|        retried every tick until confirmed. If the CLOSING write  |
//|        itself never succeeded, RUNNING remains on disk until a   |
//|        retry succeeds - see RESIDUAL RISK in NotePersistFailure. |
//| N-07c: failed InitialBalance write -> INIT_FAILED.               |
//| N-08:  missing/corrupt state fails closed, never falls back to   |
//|        RUNNING. A fresh cycle needs both keys removed.           |
//|                                                                  |
//| IMPORTANT: This is a source-level revision. It has NOT been      |
//| compiled in MetaEditor or tested on broker/demo quotes.          |
//+------------------------------------------------------------------+
#property strict
#property version   "1.21"
#property description "Cent account trend pyramiding EA - state persistence revision"

//--- Trading inputs
input double   StartLot             = 0.10;
input double   LotMultiplier        = 1.30;
input int      StepPoints           = 150;
input int      InitialStopLossPoints= 150;   // Provisional safety default; not optimized
input int      TrailingStop         = 120;
input int      BreakoutPeriod       = 20;
input double   TargetMultiplier     = 3.0;
input double   MaxDrawdownPercent   = 40.0;
input int      MaxOrders            = 8;
input int      MaxSpreadPoints      = 30;
input int      SlippagePoints       = 30;
input bool     UseEquityTarget      = true;
input int      MagicNumber          = 77701;

//--- Persistent stop states
#define STATE_RUNNING 0
#define STATE_CLOSING_TARGET 1
#define STATE_CLOSING_DD 2
#define STATE_LOCKED_TARGET 3
#define STATE_LOCKED_DD 4

//--- platform limit for a global variable name
#define GV_NAME_LIMIT 63

double   InitialBalance = 0.0;
int      StopState = STATE_RUNNING;
datetime LastEntryBarTime = 0;

//--- true while the last state write could not be confirmed
bool     StatePersistFailed = false;

//+------------------------------------------------------------------+
//| Initialization                                                    |
//+------------------------------------------------------------------+
int OnInit()
{
   if(StartLot <= 0 || LotMultiplier < 1.0 || StepPoints <= 0 ||
      InitialStopLossPoints <= 0 || TrailingStop <= 0 ||
      BreakoutPeriod < 2 || TargetMultiplier <= 1.0 ||
      MaxOrders < 1 || MaxSpreadPoints < 0 || SlippagePoints < 0 ||
      MagicNumber < 0)
   {
      Print("INIT FAILED: invalid input parameter.");
      return(INIT_PARAMETERS_INCORRECT);
   }

   //--- Key names are validated before any access to terminal global variables.
   //    An over-long name makes GlobalVariableCheck() report "absent", which
   //    would send the EA down the first-run branch for the wrong reason and
   //    postpone the real diagnosis until the first write.
   string balanceKey = BalanceKey();
   string stateKey   = StopStateKey();
   if(StringLen(balanceKey) > GV_NAME_LIMIT || StringLen(stateKey) > GV_NAME_LIMIT)
   {
      Print("INIT FAILED: state key name too long. BalanceKey=", balanceKey,
            " (", StringLen(balanceKey), " chars), StopStateKey=", stateKey,
            " (", StringLen(stateKey), " chars), platform limit=", GV_NAME_LIMIT,
            ". No state was read or written. Verify the key configuration: the name is ",
            "built from the account number, MagicNumber and Symbol() as assigned by the ",
            "broker; the symbol name must not be shortened or renamed for this purpose.");
      return(INIT_FAILED);
   }

   bool hasBalance = GlobalVariableCheck(balanceKey);
   bool hasState   = GlobalVariableCheck(stateKey);

   //--- N-08, case 1: neither key -> legitimate first run.
   //    The pair is written immediately and both writes are verified, so that
   //    "balance without state" can only mean loss or corruption later.
   if(!hasBalance && !hasState)
   {
      double freshBalance = AccountBalance();
      if(freshBalance <= 0.0)
      {
         Print("INIT FAILED: account balance is not positive: ",
               DoubleToString(freshBalance, 2));
         return(INIT_FAILED);
      }

      if(!SaveDoubleChecked(BalanceKey(), freshBalance))
      {
         Print("INIT FAILED: cannot persist InitialBalance. Trading is not started.");
         return(INIT_FAILED);
      }

      if(!SaveDoubleChecked(StopStateKey(), (double)STATE_RUNNING))
      {
         Print("INIT FAILED: cannot persist StopState=RUNNING. Trading is not started. ",
               "Operator: remove both keys to begin a new cycle: ",
               BalanceKey(), " | ", StopStateKey());
         return(INIT_FAILED);
      }

      InitialBalance = freshBalance;
      StopState = STATE_RUNNING;
      Print("CentAccelerator_Pyramid v1.21 initialized (new state pair). Symbol=", Symbol(),
            " Magic=", MagicNumber,
            " InitialBalance=", DoubleToString(InitialBalance, 2),
            " State=", StateName(StopState),
            " SL(points)=", InitialStopLossPoints);
      return(INIT_SUCCEEDED);
   }

   //--- N-08, case 2 and 5: exactly one key -> lost or corrupt state.
   //    Fail closed. The remaining key is not read as a fallback, not
   //    deleted, not repaired: recovery is an operator decision.
   if(hasBalance != hasState)
   {
      Print("INIT FAILED: incomplete state pair. InitialBalance ",
            (hasBalance ? "present" : "MISSING"),
            ", StopState ", (hasState ? "present" : "MISSING"),
            ". Keys: ", BalanceKey(), " | ", StopStateKey(),
            ". Operator action: verify account, symbol and MagicNumber, then remove BOTH keys ",
            "to start a new cycle with a new InitialBalance.");
      return(INIT_FAILED);
   }

   //--- N-08, case 3: both keys present -> load and validate.
   double storedBalance = GlobalVariableGet(BalanceKey());
   if(storedBalance <= 0.0)
   {
      Print("INIT FAILED: stored InitialBalance is invalid: ",
            DoubleToString(storedBalance, 8), ". Key=", BalanceKey());
      return(INIT_FAILED);
   }

   //--- N-08, case 4: state value must be inside the defined range.
   int storedState = (int)GlobalVariableGet(StopStateKey());
   if(storedState < STATE_RUNNING || storedState > STATE_LOCKED_DD)
   {
      Print("INIT FAILED: stored StopState is out of range: ", storedState,
            ". Key=", StopStateKey());
      return(INIT_FAILED);
   }

   InitialBalance = storedBalance;
   StopState = storedState;
   Print("CentAccelerator_Pyramid v1.21 initialized (loaded state). Symbol=", Symbol(),
         " Magic=", MagicNumber,
         " InitialBalance=", DoubleToString(InitialBalance, 2),
         " State=", StateName(StopState),
         " SL(points)=", InitialStopLossPoints);

   if(StopState == STATE_CLOSING_TARGET || StopState == STATE_CLOSING_DD)
      Print("Restored in CLOSING state: positions will be closed on every tick, ",
            "no new entries are allowed.");

   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Deinitialization                                                  |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   Print("CentAccelerator_Pyramid stopped. Reason=", reason);
}

//+------------------------------------------------------------------+
//| Main tick                                                         |
//+------------------------------------------------------------------+
void OnTick()
{
   RefreshRates();

   //--- A state write that could not be confirmed is retried before anything
   //    else. While it is unconfirmed the EA opens no new risk (N-07a, N-07b).
   if(StatePersistFailed)
      RetryPersistState();

   // Always manage existing positions, regardless of current spread.
   ManageTrailing();

   //--- A close request remains active until every matching position is gone.
   //    This branch also handles a restart inside CLOSING_*: no entries are
   //    considered while it runs, and a failed close never relaxes the state.
   if(StopState == STATE_CLOSING_TARGET || StopState == STATE_CLOSING_DD)
   {
      CloseAllOrders();
      if(CountOrders() == 0)
         LockState((StopState == STATE_CLOSING_TARGET)
                   ? STATE_LOCKED_TARGET : STATE_LOCKED_DD);
      return;
   }

   if(StopState == STATE_LOCKED_TARGET || StopState == STATE_LOCKED_DD)
   {
      if(StatePersistFailed)
         RetryPersistState();
      return;
   }

   //--- Account-equity guards. Each instance has its own symbol-scoped baseline,
   //    but AccountEquity() itself is account-wide.
   if(UseEquityTarget && AccountEquity() >= InitialBalance * TargetMultiplier)
   {
      BeginClose(STATE_CLOSING_TARGET);
      CloseAllOrders();
      if(CountOrders() == 0)
         LockState(STATE_LOCKED_TARGET);
      return;
   }

   if(MaxDrawdownPercent > 0.0 &&
      AccountEquity() <= InitialBalance * (1.0 - MaxDrawdownPercent / 100.0))
   {
      BeginClose(STATE_CLOSING_DD);
      CloseAllOrders();
      if(CountOrders() == 0)
         LockState(STATE_LOCKED_DD);
      return;
   }

   //--- No new risk while persistence of the current state is unconfirmed.
   if(StatePersistFailed)
      return;

   // Spread blocks new risk only. It must not block trailing/position care.
   if((Ask - Bid) / Point > MaxSpreadPoints)
      return;

   int orders = CountOrders();
   if(orders == 0)
      TryEntry();
   else if(orders < MaxOrders)
      CheckPyramiding();
}

//+------------------------------------------------------------------+
//| Start a persistent close procedure                                |
//+------------------------------------------------------------------+
bool BeginClose(const int requestedState)
{
   StopState = requestedState;
   Print("Close procedure started. State=", StateName(StopState));

   if(!SaveDoubleChecked(StopStateKey(), (double)StopState))
   {
      //--- N-07a: the close procedure goes on in memory, but new entries are
      //    blocked for the rest of the session and the write is retried.
      NotePersistFailure("begin close");
      return(false);
   }

   return(true);
}

//+------------------------------------------------------------------+
//| Move to a locked state and confirm it is persisted               |
//+------------------------------------------------------------------+
void LockState(const int lockedState)
{
   StopState = lockedState;
   Print("All EA positions closed. Trading locked. State=", StateName(StopState));

   //--- N-07b: if this write fails the disk keeps CLOSING_*, so a restart
   //    re-enters the closing branch instead of resuming trading. The write
   //    is retried on every tick until confirmed.
   if(!SaveDoubleChecked(StopStateKey(), (double)StopState))
      NotePersistFailure("lock");
}

//+------------------------------------------------------------------+
//| Persistence failure bookkeeping                                   |
//+------------------------------------------------------------------+
//--- RESIDUAL RISK (documented, not fixed here): the platform offers no
//    atomic multi-key store. If the CLOSING_* write fails and the terminal is
//    killed before any retry succeeds, the disk still holds RUNNING and the
//    EA would trade after restart. A successful CLOSING or LOCKED write
//    closes this window; a failed InitialBalance write at init blocks start-up
//    entirely (N-07c).
void NotePersistFailure(const string what)
{
   StatePersistFailed = true;
   Print("CRITICAL: state persistence not confirmed (", what,
         "). New entries blocked; retry on every tick. State=", StateName(StopState));
}

void RetryPersistState()
{
   if(SaveDoubleChecked(StopStateKey(), (double)StopState))
   {
      StatePersistFailed = false;
      Print("State persistence restored. State=", StateName(StopState));
   }
}

//+------------------------------------------------------------------+
//| Calculate initial SL; reject entry if broker distance is invalid  |
//+------------------------------------------------------------------+
bool CalculateInitialStop(const int orderType, const double openPrice, double &sl)
{
   int stopLevel = (int)MarketInfo(Symbol(), MODE_STOPLEVEL);
   int freezeLevel = (int)MarketInfo(Symbol(), MODE_FREEZELEVEL);
   int minimumDistance = MathMax(stopLevel, freezeLevel);

   // Do not silently widen or otherwise alter the configured risk distance.
   if(InitialStopLossPoints <= minimumDistance)
   {
      Print("ENTRY BLOCKED: InitialStopLossPoints=", InitialStopLossPoints,
            " must exceed broker stop/freeze distance=", minimumDistance);
      return(false);
   }

   if(orderType == OP_BUY)
      sl = NormalizeDouble(openPrice - InitialStopLossPoints * Point, Digits);
   else if(orderType == OP_SELL)
      sl = NormalizeDouble(openPrice + InitialStopLossPoints * Point, Digits);
   else
      return(false);

   return(sl > 0.0);
}

//+------------------------------------------------------------------+
//| Send an order with an initial SL                                  |
//+------------------------------------------------------------------+
bool SendProtectedOrder(const int orderType, const double lots, const string comment)
{
   RefreshRates();

   double price = (orderType == OP_BUY) ? Ask : Bid;
   double sl = 0.0;
   if(!CalculateInitialStop(orderType, price, sl))
      return(false);

   ResetLastError();
   double marginAfter = AccountFreeMarginCheck(Symbol(), orderType, lots);
   int marginError = GetLastError();
   if(marginAfter <= 0.0 || marginError == 134)
   {
      Print("ENTRY BLOCKED: insufficient free margin. lots=", lots,
            " error=", marginError);
      return(false);
   }

   ResetLastError();
   int ticket = OrderSend(Symbol(), orderType, lots, price, SlippagePoints,
                          sl, 0, comment, MagicNumber, 0,
                          (orderType == OP_BUY) ? clrGreen : clrRed);

   if(ticket < 0)
   {
      int err = GetLastError();
      Print("OrderSend failed; no unprotected fallback is attempted. Type=",
            orderType, " lots=", DoubleToString(lots, 2), " error=", err);
      return(false);
   }

   Print("Protected order opened. Ticket=", ticket,
         " lots=", DoubleToString(lots, 2),
         " SL=", DoubleToString(sl, Digits));
   return(true);
}

//+------------------------------------------------------------------+
//| Donchian breakout entry                                           |
//+------------------------------------------------------------------+
void TryEntry()
{
   int hiIdx = iHighest(Symbol(), Period(), MODE_HIGH, BreakoutPeriod, 1);
   int loIdx = iLowest(Symbol(), Period(), MODE_LOW, BreakoutPeriod, 1);
   if(hiIdx < 0 || loIdx < 0)
      return;

   double highLevel = iHigh(Symbol(), Period(), hiIdx);
   double lowLevel  = iLow(Symbol(), Period(), loIdx);
   double lot = NormalizeLot(StartLot);

   if(lot <= 0.0)
      return;

   if(Ask > highLevel)
      SendProtectedOrder(OP_BUY, lot, "Accel_Buy");
   else if(Bid < lowLevel)
      SendProtectedOrder(OP_SELL, lot, "Accel_Sell");
}

//+------------------------------------------------------------------+
//| Add only in the direction of the latest position's profit         |
//+------------------------------------------------------------------+
void CheckPyramiding()
{
   int lastType = -1;
   double lastOpenPrice = 0.0;
   double lastLot = 0.0;
   datetime lastOpenTime = 0;
   int total = 0;
   int lastTicket = -1;

   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES))
         continue;
      if(!IsOurSelectedOrder())
         continue;
      if(OrderType() != OP_BUY && OrderType() != OP_SELL)
         continue;

      total++;
      if(lastTicket < 0 || OrderOpenTime() > lastOpenTime ||
         (OrderOpenTime() == lastOpenTime && OrderTicket() > lastTicket))
      {
         lastType = OrderType();
         lastOpenPrice = OrderOpenPrice();
         lastLot = OrderLots();
         lastOpenTime = OrderOpenTime();
         lastTicket = OrderTicket();
      }
   }

   if(total == 0 || lastType < 0)
      return;

   double nextLot = NormalizeLot(lastLot * LotMultiplier);
   if(nextLot <= 0.0)
      return;

   if(lastType == OP_BUY && Ask >= lastOpenPrice + StepPoints * Point)
      SendProtectedOrder(OP_BUY, nextLot, "Pyramid_Buy");
   else if(lastType == OP_SELL && Bid <= lastOpenPrice - StepPoints * Point)
      SendProtectedOrder(OP_SELL, nextLot, "Pyramid_Sell");
}

//+------------------------------------------------------------------+
//| Trailing stop                                                     |
//+------------------------------------------------------------------+
void ManageTrailing()
{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES))
         continue;
      if(!IsOurSelectedOrder())
         continue;

      int type = OrderType();
      if(type != OP_BUY && type != OP_SELL)
         continue;

      int stopLevel = (int)MarketInfo(Symbol(), MODE_STOPLEVEL);
      int freezeLevel = (int)MarketInfo(Symbol(), MODE_FREEZELEVEL);
      int minDistance = MathMax(stopLevel, freezeLevel);
      double candidate = 0.0;

      RefreshRates();

      if(type == OP_BUY)
      {
         if(Bid - OrderOpenPrice() <= TrailingStop * Point)
            continue;

         candidate = Bid - TrailingStop * Point;
         double maximumAllowed = Bid - minDistance * Point;
         if(candidate > maximumAllowed)
            candidate = maximumAllowed;

         candidate = NormalizeDouble(candidate, Digits);
         if(candidate <= 0.0)
            continue;

         if(OrderStopLoss() == 0.0 || candidate > OrderStopLoss() + Point * 0.5)
         {
            ResetLastError();
            if(!OrderModify(OrderTicket(), OrderOpenPrice(), candidate,
                            OrderTakeProfit(), 0, clrNONE))
               Print("BUY trailing modify failed. Ticket=", OrderTicket(),
                     " error=", GetLastError());
         }
      }
      else if(type == OP_SELL)
      {
         if(OrderOpenPrice() - Ask <= TrailingStop * Point)
            continue;

         candidate = Ask + TrailingStop * Point;
         double minimumAllowed = Ask + minDistance * Point;
         if(candidate < minimumAllowed)
            candidate = minimumAllowed;

         candidate = NormalizeDouble(candidate, Digits);
         if(candidate <= 0.0)
            continue;

         if(OrderStopLoss() == 0.0 || candidate < OrderStopLoss() - Point * 0.5)
         {
            ResetLastError();
            if(!OrderModify(OrderTicket(), OrderOpenPrice(), candidate,
                            OrderTakeProfit(), 0, clrNONE))
               Print("SELL trailing modify failed. Ticket=", OrderTicket(),
                     " error=", GetLastError());
         }
      }
   }
}

//+------------------------------------------------------------------+
//| Identify only this chart symbol + this EA magic                   |
//+------------------------------------------------------------------+
bool IsOurSelectedOrder()
{
   return(OrderSymbol() == Symbol() && OrderMagicNumber() == MagicNumber);
}

//+------------------------------------------------------------------+
//| Count this EA's market positions                                  |
//+------------------------------------------------------------------+
int CountOrders()
{
   int count = 0;
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES))
         continue;
      if(IsOurSelectedOrder() &&
         (OrderType() == OP_BUY || OrderType() == OP_SELL))
         count++;
   }
   return(count);
}

//+------------------------------------------------------------------+
//| Retry closing all matching positions on every tick                |
//+------------------------------------------------------------------+
void CloseAllOrders()
{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      if(!OrderSelect(i, SELECT_BY_POS, MODE_TRADES))
         continue;
      if(!IsOurSelectedOrder())
         continue;

      int type = OrderType();
      if(type != OP_BUY && type != OP_SELL)
         continue;

      RefreshRates();
      double closePrice = (type == OP_BUY) ? Bid : Ask;

      ResetLastError();
      if(!OrderClose(OrderTicket(), OrderLots(), closePrice,
                     SlippagePoints, clrNONE))
      {
         Print("Close failed; retry will occur on a later tick. Ticket=",
               OrderTicket(), " error=", GetLastError());
      }
   }
}

//+------------------------------------------------------------------+
//| Lot normalization: floor to broker step, never round upward       |
//+------------------------------------------------------------------+
double NormalizeLot(double lot)
{
   double minLot = MarketInfo(Symbol(), MODE_MINLOT);
   double maxLot = MarketInfo(Symbol(), MODE_MAXLOT);
   double step = MarketInfo(Symbol(), MODE_LOTSTEP);

   if(step <= 0.0 || minLot <= 0.0 || maxLot < minLot)
   {
      Print("LOT BLOCKED: invalid broker lot specification.");
      return(0.0);
   }

   double normalized = MathFloor((lot + 1e-10) / step) * step;
   normalized = NormalizeDouble(normalized, LotDigits(step));

   if(normalized < minLot)
   {
      Print("LOT BLOCKED: calculated lot below broker minimum. Requested=",
            DoubleToString(lot, 4), " normalized=", DoubleToString(normalized, 4),
            " minimum=", DoubleToString(minLot, 4));
      return(0.0);
   }

   if(normalized > maxLot)
      normalized = MathFloor(maxLot / step) * step;

   normalized = NormalizeDouble(normalized, LotDigits(step));
   if(normalized < minLot || normalized > maxLot)
      return(0.0);

   return(normalized);
}

//+------------------------------------------------------------------+
//| Decimal places required by lot step                               |
//+------------------------------------------------------------------+
int LotDigits(const double step)
{
   for(int d = 0; d <= 8; d++)
   {
      if(MathAbs(NormalizeDouble(step, d) - step) < 1e-8)
         return(d);
   }
   return(8);
}

//+------------------------------------------------------------------+
//| Symbol-scoped keys prevent different chart instances sharing     |
//| the same initial balance/lock state.                              |
//+------------------------------------------------------------------+
string StateKeyPrefix()
{
   return("CentAccel_" + IntegerToString(AccountNumber()) + "_" +
          IntegerToString(MagicNumber) + "_" + Symbol());
}

string BalanceKey()
{
   return(StateKeyPrefix() + "_InitialBalance");
}

string StopStateKey()
{
   return(StateKeyPrefix() + "_StopState");
}

string StateName(const int state)
{
   switch(state)
   {
      case STATE_RUNNING:        return("RUNNING");
      case STATE_CLOSING_TARGET: return("CLOSING_TARGET");
      case STATE_CLOSING_DD:     return("CLOSING_DD");
      case STATE_LOCKED_TARGET:  return("LOCKED_TARGET");
      case STATE_LOCKED_DD:      return("LOCKED_DD");
   }
   return("UNKNOWN");
}

//+------------------------------------------------------------------+
//| Checked write: name limit, write result, read-back value (N-07)   |
//+------------------------------------------------------------------+
bool SaveDoubleChecked(const string key, const double value)
{
   if(StringLen(key) > GV_NAME_LIMIT)
   {
      Print("PERSIST FAILED: key length ", StringLen(key),
            " exceeds platform limit ", GV_NAME_LIMIT, ". Key=", key);
      return(false);
   }

   ResetLastError();
   if(GlobalVariableSet(key, value) == 0)
   {
      Print("PERSIST FAILED: GlobalVariableSet error=", GetLastError(),
            " key=", key, " value=", DoubleToString(value, 8));
      return(false);
   }

   if(!GlobalVariableCheck(key))
   {
      Print("PERSIST FAILED: key absent after write. Key=", key);
      return(false);
   }

   //--- Stored as double and returned bit-identical, so exact comparison is
   //    correct here: no epsilon is involved.
   double back = GlobalVariableGet(key);
   if(back != value)
   {
      Print("PERSIST FAILED: read-back mismatch. Key=", key,
            " written=", DoubleToString(value, 8),
            " read=", DoubleToString(back, 8));
      return(false);
   }

   return(true);
}
//+------------------------------------------------------------------+
