"""Kline socket queue. Forming candles are dropped before the queue, so a stalled
consumer finds only closed candles waiting. When the queue still reaches
``MAX_QUEUE_SIZE`` the socket is closed and the consumer gets ``forced_reconnect``
after the queued messages, instead of a read loop that stops silently.

Run with ``PYTHONPATH=. pytest tests``.
"""
import asyncio
import json

from websockets.protocol import State  # also makes ws.protocol resolvable in ws_basics

from binance_ingestor.api import (get_coin_futures_multi_candlesticks_socket, get_spot_multi_candlesticks_socket,
                                   get_usdt_futures_multi_candlesticks_socket)
from binance_ingestor.api.binance_market_ws import ClosedKlineWebsocket, is_open_kline
from binance_ingestor.api.ws_basics import WSListenerState
from binance_ingestor.component.candle_listener import CandleListener


def kline_msg(symbol, closed, compact=True):
    payload = {
        "stream": f"{symbol.lower()}@kline_1m",
        "data": {
            "e": "kline", "E": 1764600000000, "s": symbol,
            "k": {"t": 1764599940000, "T": 1764599999999, "s": symbol, "i": "1m", "f": 1, "L": 2,
                  "o": "1.0", "c": "1.1", "h": "1.2", "l": "0.9", "v": "10", "n": 3, "x": closed,
                  "q": "11", "V": "5", "Q": "5.5", "B": "0"},
        },
    }
    return json.dumps(payload, separators=(",", ":") if compact else None)


class FakeConnection:
    """Stands in for the websockets connection: hands out ``messages`` in order, then
    keeps repeating the last one when ``repeat`` is set, or cancels the read loop."""

    def __init__(self, messages, repeat=False):
        self.messages = list(messages)
        self.repeat = repeat
        self.state = State.OPEN
        self.closed_with = None

    async def recv(self):
        if len(self.messages) > 1 or (self.messages and not self.repeat):
            return self.messages.pop(0)
        if self.repeat and self.messages:
            return self.messages[0]
        raise asyncio.CancelledError

    async def close(self, code=1000):
        self.closed_with = code
        self.state = State.CLOSED


def streaming_socket(conn):
    socket = ClosedKlineWebsocket(url="wss://example.invalid/", path="btcusdt@kline_1m")
    socket.ws = conn
    socket.ws_state = WSListenerState.STREAMING
    return socket


def drain(socket):
    items = []
    while not socket._queue.empty():
        items.append(socket._queue.get_nowait())
    return items


def test_kline_sockets_drop_forming_candles():
    for factory in (get_usdt_futures_multi_candlesticks_socket, get_spot_multi_candlesticks_socket,
                    get_coin_futures_multi_candlesticks_socket):
        assert isinstance(factory(["BTCUSDT"], "1m"), ClosedKlineWebsocket)


def test_handle_message_keeps_closed_and_non_kline_messages():
    socket = ClosedKlineWebsocket(url="wss://example.invalid/", path="btcusdt@kline_1m")
    assert socket._handle_message(kline_msg("BTCUSDT", False)) is None
    # spacing the fast path does not recognise: parsed and still dropped
    assert socket._handle_message(kline_msg("BTCUSDT", False, compact=False)) is None
    closed = socket._handle_message(kline_msg("BTCUSDT", True))
    assert closed["data"]["k"]["x"] is True
    assert socket._handle_message(kline_msg("BTCUSDT", True, compact=False))["data"]["s"] == "BTCUSDT"
    assert socket._handle_message('{"result":null,"id":1}') == {"result": None, "id": 1}
    assert socket._handle_message("not json") is None


def test_is_open_kline_only_matches_forming_kline_pushes():
    assert is_open_kline(json.loads(kline_msg("BTCUSDT", False)))
    assert not is_open_kline(json.loads(kline_msg("BTCUSDT", True)))
    assert not is_open_kline({"data": {"e": "markPriceUpdate"}})
    assert not is_open_kline({"e": "forced_reconnect"})


def test_read_loop_queues_only_closed_candles():
    messages = [kline_msg("BTCUSDT", False)] * 50 + [kline_msg("BTCUSDT", True), kline_msg("ETHUSDT", False),
                                                     kline_msg("ETHUSDT", True, compact=False)]
    socket = streaming_socket(FakeConnection(messages))

    asyncio.run(asyncio.wait_for(socket._read_loop(), timeout=2))

    items = drain(socket)
    assert [m["data"]["s"] for m in items] == ["BTCUSDT", "ETHUSDT"]
    assert all(m["data"]["k"]["x"] for m in items)


def test_forming_candles_never_fill_the_queue():
    """The old failure: thousands of forming-candle pushes behind one stall."""
    conn = FakeConnection([kline_msg("BTCUSDT", False)] * 5000 + [kline_msg("BTCUSDT", True)])
    socket = streaming_socket(conn)

    asyncio.run(asyncio.wait_for(socket._read_loop(), timeout=5))

    assert conn.closed_with is None
    assert len(drain(socket)) == 1


def test_overflow_keeps_queued_candles_and_forces_reconnect():
    conn = FakeConnection([kline_msg("BTCUSDT", True)], repeat=True)
    socket = streaming_socket(conn)
    socket.MAX_QUEUE_SIZE = 3

    asyncio.run(asyncio.wait_for(socket._read_loop(), timeout=2))

    items = drain(socket)
    assert len(items) == 4
    assert all(m["data"]["s"] == "BTCUSDT" for m in items[:3])
    assert items[-1] == {"e": "forced_reconnect"}
    assert conn.closed_with == 1011
    assert socket.ws_state == WSListenerState.EXITING
    assert socket._handle_read_loop is None


def test_listener_processes_queued_candles_then_redials_on_overflow():
    """CandleListener.start_listen: the candles queued before the overflow reach the
    market queue, then the sentinel makes it build a new socket at once."""
    market_queue = asyncio.Queue()
    listener = CandleListener("usdt_perp", ["BTCUSDT"], "1m", market_queue)
    dials = []

    class OverflowedSocket:
        def __init__(self):
            self.queue = asyncio.Queue()
            for _ in range(3):
                self.queue.put_nowait(json.loads(kline_msg("BTCUSDT", True)))
            self.queue.put_nowait({"e": "forced_reconnect"})

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def recv(self):
            return await asyncio.wait_for(self.queue.get(), timeout=1)

    class StopListening(Exception):
        pass

    def factory(symbols, interval):
        dials.append(set(symbols))
        if len(dials) > 1:
            raise StopListening
        return OverflowedSocket()

    listener.VENUE_SOCKETS = {key: factory for key in CandleListener.VENUE_SOCKETS}

    async def run():
        try:
            await asyncio.wait_for(listener.start_listen(), timeout=2)
        except StopListening:
            pass

    asyncio.run(run())
    assert len(dials) == 2
    assert market_queue.qsize() == 3
