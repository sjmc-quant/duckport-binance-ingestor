from .ws_basics import ReconnectingWebsocket
from binance_ingestor.config import proxy

SPOT_STREAM_URL = 'wss://stream.binance.com:9443/'
USDT_FUTURES_FSTREAM_URL = 'wss://fstream.binance.com/'
COIN_FUTURES_DSTREAM_URL = 'wss://dstream.binance.com/'


def is_open_kline(msg) -> bool:
    """True for a combined-stream kline push whose candle has not closed yet."""
    data = msg.get('data') if isinstance(msg, dict) else None
    if not isinstance(data, dict) or data.get('e') != 'kline':
        return False
    candle = data.get('k')
    return isinstance(candle, dict) and not candle.get('x', False)


class ClosedKlineWebsocket(ReconnectingWebsocket):
    """Kline socket that queues only closed candles.

    Binance pushes a symbol's forming candle about every 250 ms (futures) or every
    second (spot) and the closed candle once per bar. Only the closed one is used, so
    the rest are dropped here, before they reach the queue. A consumer that stalls for
    a few seconds then finds at most one candle per symbol and bar waiting.
    """

    OPEN_MARKER = '"x":false'

    def _handle_message(self, evt):
        # Fast path: skip parsing the forming candles. If Binance changes the spacing the
        # marker stops matching and every message is parsed and checked below instead.
        if isinstance(evt, str) and self.OPEN_MARKER in evt:
            return None
        msg = super()._handle_message(evt)
        if msg is None or is_open_kline(msg):
            return None
        return msg


def get_coin_futures_multi_candlesticks_socket(symbols, time_inteval):
    channels = [f'{s.lower()}@kline_{time_inteval}' for s in symbols]
    return ClosedKlineWebsocket(
        path='/'.join(channels),
        url=COIN_FUTURES_DSTREAM_URL,
        prefix='stream?streams=',
        proxy=proxy
    )


def get_usdt_futures_multi_candlesticks_socket(symbols, time_inteval):
    channels = [f'{s.lower()}@kline_{time_inteval}' for s in symbols]
    return ClosedKlineWebsocket(
        path='/'.join(channels),
        url=USDT_FUTURES_FSTREAM_URL,
        prefix='market/stream?streams=',
        proxy=proxy
    )

def get_spot_multi_candlesticks_socket(symbols, time_inteval):
    channels = [f'{s.lower()}@kline_{time_inteval}' for s in symbols]
    return ClosedKlineWebsocket(
        path='/'.join(channels),
        url=SPOT_STREAM_URL,
        prefix='stream?streams=',
        proxy=proxy
    )
