import os
import sys
import time
from datetime import datetime

import MetaTrader5 as mt5

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import INITIAL_LOT_SIZE, MAGIC_NUMBER, MIN_HOLD_BARS, SIGNAL_BUY_THRESH, SIGNAL_SELL_THRESH, SYMBOL
from engine import QuantumEngine
from features import fetch_live_data


class LiveBot:
    def __init__(self):
        print("Starting Live Bot initialization...")
        if not mt5.initialize():
            print("Failed to initialize MT5")
            mt5.shutdown()
            sys.exit()

        print(f"MT5 Initialized. Terminal: {mt5.terminal_info().path}")
        self.engine = QuantumEngine()
        self.last_bar_time = None
        self.bars_since_entry = 0

    def get_active_position(self):
        positions = mt5.positions_get(symbol=SYMBOL)
        if positions is None:
            print(f"[BOT] positions_get failed: {mt5.last_error()}")
            return None

        owned = [p for p in positions if getattr(p, "magic", None) == MAGIC_NUMBER]
        if not owned:
            return None
        if len(owned) > 1:
            print(f"[BOT] Multiple bot-owned positions detected for {SYMBOL}: {[p.ticket for p in owned]}")
        return owned[0]

    def _log_trade_error(self, action: str, request: dict, result) -> None:
        print(
            f"[BOT] {action} failed | retcode={getattr(result, 'retcode', None)} "
            f"| request={request} | last_error={mt5.last_error()}"
        )

    def close_position(self, position):
        tick = mt5.symbol_info_tick(SYMBOL)
        if tick is None:
            print(f"[BOT] symbol_info_tick failed: {mt5.last_error()}")
            return False

        price = tick.bid if position.type == mt5.POSITION_TYPE_BUY else tick.ask
        order_type = mt5.ORDER_TYPE_SELL if position.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": position.volume,
            "type": order_type,
            "position": position.ticket,
            "price": price,
            "deviation": 20,
            "magic": MAGIC_NUMBER,
            "comment": "Quantum Engine Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            self._log_trade_error("close", request, result)
            return False
        print(f"[BOT] Closed position {position.ticket}")
        return True

    def open_position(self, direction):
        tick = mt5.symbol_info_tick(SYMBOL)
        if tick is None:
            print(f"[BOT] symbol_info_tick failed: {mt5.last_error()}")
            return False

        price = tick.ask if direction == 1 else tick.bid
        order_type = mt5.ORDER_TYPE_BUY if direction == 1 else mt5.ORDER_TYPE_SELL
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": SYMBOL,
            "volume": INITIAL_LOT_SIZE,
            "type": order_type,
            "price": price,
            "deviation": 20,
            "magic": MAGIC_NUMBER,
            "comment": "Quantum Engine Open",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            self._log_trade_error("open", request, result)
            return False

        print(f"[BOT] Opened {'BUY' if direction == 1 else 'SELL'} position: {result.order}")
        self.bars_since_entry = 0
        return True

    def run(self):
        print(f"=== Bot starting execution loop for {SYMBOL} ===")
        try:
            while True:
                rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 1)
                if rates is None or len(rates) == 0:
                    time.sleep(1)
                    continue

                current_bar_time = rates[0]["time"]
                if self.last_bar_time == current_bar_time:
                    time.sleep(0.5)
                    continue

                print(f"[{datetime.now()}] New M1 bar closed. Processing...")
                self.last_bar_time = current_bar_time
                self.bars_since_entry += 1

                try:
                    df = fetch_live_data(SYMBOL)
                    result = self.engine.predict(df)
                except Exception as exc:
                    print(f"[BOT] Inference skipped: {exc}")
                    continue

                print(f"   Signals -> BUY: {result['buy']:.4f} | SELL: {result['sell']:.4f} | HOLD: {result['hold']:.4f}")
                pos = self.get_active_position()

                if pos is None:
                    if result["buy"] > SIGNAL_BUY_THRESH:
                        self.open_position(1)
                    elif result["sell"] > SIGNAL_SELL_THRESH:
                        self.open_position(-1)
                else:
                    pos_type = pos.type
                    if self.bars_since_entry >= MIN_HOLD_BARS:
                        if pos_type == mt5.POSITION_TYPE_BUY and result["sell"] > SIGNAL_SELL_THRESH:
                            print("Reversing position from BUY to SELL")
                            if self.close_position(pos):
                                self.open_position(-1)
                        elif pos_type == mt5.POSITION_TYPE_SELL and result["buy"] > SIGNAL_BUY_THRESH:
                            print("Reversing position from SELL to BUY")
                            if self.close_position(pos):
                                self.open_position(1)
        except KeyboardInterrupt:
            print("\nBot stopped by user.")
        finally:
            mt5.shutdown()


if __name__ == "__main__":
    bot = LiveBot()
    bot.run()
