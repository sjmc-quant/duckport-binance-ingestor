"""Kline socket queue. Forming candles are dropped before the queue, so a stalled
consumer finds only closed candles waiting. When the queue still reaches
``MAX_QUEUE_SIZE`` the socket is closed and the consumer gets ``forced_reconnect``
after the queued messages, instead of a read loop that stops silently.

The queue is therefore quiet between closes (almost a whole bar), so ``recv`` has no
timeout. The read loop judges the connection by what the socket delivers and queues
``forced_reconnect`` whenever it stops.

Run with ``PYTHONPATH=. pytest tests``.
"""
import asyncio
import json

from websockets.protocol import State  # also makes ws.protocol resolvable in ws_basics

from binance_ingestor.api import (get_coin_futures_multi_candlesticks_socket, get_spot_multi_candlesticks_socket,
                                   get_usdt_futures_multi_candlesticks_socket)
from binance_ingestor.api.binance_market_ws import ClosedKlineWebsocket, is_open_kline
from binance_ingestor.api import ws_basics
from binance_ingestor.component import candle_listener
from binance_ingestor.api.ws_basics import WSListenerState
from binance_ingestor.component.candle_listener import CandleListener, MarketListener
from binance_ingestor.config import FETCH_CONCURRENCY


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


SENTINEL = {"e": "forced_reconnect"}


def drain(socket, keep_sentinel=False):
    items = []
    while not socket._queue.empty():
        items.append(socket._queue.get_nowait())
    return items if keep_sentinel else [m for m in items if m != SENTINEL]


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

    items = drain(socket, keep_sentinel=True)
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


def test_recv_waits_past_timeout_on_a_quiet_queue():
    """0.7.3 regression: with only closed candles queued, a 5m group is silent for
    almost five minutes, and recv's own timeout redialed every connection each minute."""
    socket = ClosedKlineWebsocket(url="wss://example.invalid/", path="btcusdt@kline_5m")
    socket.TIMEOUT = 0.05

    async def run():
        waiter = asyncio.ensure_future(socket.recv())
        await asyncio.sleep(0.3)
        assert not waiter.done()
        socket._queue.put_nowait({"data": {}})
        assert await asyncio.wait_for(waiter, timeout=1) == {"data": {}}

    asyncio.run(run())


def test_forming_candles_keep_the_connection_alive():
    class Forming(FakeConnection):
        async def recv(self):
            await asyncio.sleep(0.01)
            return kline_msg("BTCUSDT", False)

    conn = Forming([])
    socket = streaming_socket(conn)
    socket.TIMEOUT = 0.05

    async def run():
        task = asyncio.ensure_future(socket._read_loop())
        await asyncio.sleep(0.3)
        assert not task.done()
        assert conn.closed_with is None
        assert socket._queue.empty()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_silent_socket_is_closed_and_consumer_redials():
    class Silent(FakeConnection):
        async def recv(self):
            await asyncio.sleep(3600)

    conn = Silent([])
    socket = streaming_socket(conn)
    socket.TIMEOUT = 0.05

    async def run():
        await asyncio.wait_for(socket._read_loop(), timeout=2)
        assert await asyncio.wait_for(socket.recv(), timeout=1) == SENTINEL

    asyncio.run(run())
    assert conn.closed_with == 1011


def test_read_loop_always_ends_with_one_sentinel():
    socket = streaming_socket(FakeConnection([kline_msg("BTCUSDT", True)]))

    asyncio.run(asyncio.wait_for(socket._read_loop(), timeout=2))

    items = drain(socket, keep_sentinel=True)
    assert items[-1] == SENTINEL
    assert items.count(SENTINEL) == 1


def test_failed_first_connect_retries_then_wakes_the_consumer(monkeypatch):
    """Without a read loop after a failed first dial nothing would ever wake recv."""
    dials = []

    class Refused:
        async def __aenter__(self):
            dials.append(1)
            raise OSError("refused")

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(ws_basics.ws, "connect", lambda *a, **k: Refused())
    monkeypatch.setattr(ClosedKlineWebsocket, "_get_reconnect_wait", lambda self, attempts: 0)

    async def run():
        socket = ClosedKlineWebsocket(url="wss://example.invalid/", path="btcusdt@kline_1m")
        socket.MAX_RECONNECTS = 2
        await socket.connect()
        assert await asyncio.wait_for(socket.recv(), timeout=2) == SENTINEL

    asyncio.run(run())
    assert len(dials) == 2  # the first dial and the one retry MAX_RECONNECTS = 2 allows


def test_symbol_change_cuts_the_group_socket_at_once():
    class Group:
        def __init__(self):
            self.symbols, self.forced, self.flagged = set(), 0, 0

        def add_symbols(self, *symbols):
            self.symbols.update(symbols)

        def remove_symbols(self, *symbols):
            self.symbols.difference_update(symbols)

        def reconnect(self):
            self.flagged += 1

        async def force_reconnect(self):
            self.forced += 1

    listener = MarketListener("usdt_perp")
    listener.symbols = {"AAAUSDT"}
    listener.listeners = {i: Group() for i in range(FETCH_CONCURRENCY)}

    asyncio.run(listener.update_exginfo(["AAAUSDT", "NEWUSDT"]))

    group = listener.listeners[hash("NEWUSDT") % FETCH_CONCURRENCY]
    assert group.forced == 1 and group.flagged == 0
    assert sum(g.forced for g in listener.listeners.values()) == 1


def test_exchange_info_is_read_after_the_close_not_at_it(monkeypatch):
    """Reading and saving exchangeInfo blocks the loop for seconds; at the close that
    delayed the bar's own candles. It now waits EXGINFO_DELAY_SEC first."""
    events = []

    class Stop(Exception):
        pass

    async def until_close(run_time):
        events.append("close")

    async def fake_sleep(seconds):
        events.append(("sleep", seconds))

    listener = MarketListener("usdt_perp")

    async def get_exginfo():
        events.append("get_exginfo")
        return ["AAAUSDT"]

    async def update_exginfo(symbols):
        events.append(("update_exginfo", symbols))
        raise Stop

    monkeypatch.setattr(candle_listener, "async_sleep_until_run_time", until_close)
    monkeypatch.setattr(candle_listener.asyncio, "sleep", fake_sleep)
    listener.get_exginfo = get_exginfo
    listener.update_exginfo = update_exginfo

    try:
        asyncio.run(listener.scheduled_run())
    except Stop:
        pass
    assert events == ["close", ("sleep", MarketListener.EXGINFO_DELAY_SEC), "get_exginfo",
                      ("update_exginfo", ["AAAUSDT"])]
    assert MarketListener.EXGINFO_DELAY_SEC >= 10
