import asyncio
import gzip
import json
from enum import Enum
from random import random
from socket import gaierror
from typing import Optional
from urllib.parse import urlparse

import websockets as ws
from websockets.exceptions import ConnectionClosedError

from binance_ingestor.api.exceptions import BinanceWebsocketUnableToConnect
from binance_ingestor.utils import get_loop, get_logger


class WSListenerState(Enum):
    INITIALISING = 'Initialising'
    STREAMING = 'Streaming'
    RECONNECTING = 'Reconnecting'
    EXITING = 'Exiting'


class ReconnectingWebsocket:
    MAX_RECONNECTS = 5
    MAX_RECONNECT_SECONDS = 60
    MIN_RECONNECT_WAIT = 0.1
    TIMEOUT = 60
    NO_MESSAGE_RECONNECT_TIMEOUT = 60
    MAX_QUEUE_SIZE = 1000

    def __init__(self,
                 url: str,
                 path: Optional[str] = None,
                 prefix: str = 'ws/',
                 is_binary: bool = False,
                 exit_coro=None,
                 proxy: Optional[str] = None):
        self._loop = get_loop()
        self._log = get_logger()
        self._path = path
        self._url = url
        self._exit_coro = exit_coro
        self._prefix = prefix
        self._reconnects = 0
        self._is_binary = is_binary
        self._conn = None
        self._socket = None
        self.ws: Optional[ws.WebSocketClientProtocol] = None
        self.ws_state = WSListenerState.INITIALISING
        self._queue = asyncio.Queue()
        self._reconnect_queued = False
        self._handle_read_loop = None
        self._proxy = proxy

    async def __aenter__(self):
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._exit_coro:
            await self._exit_coro(self._path)
        self.ws_state = WSListenerState.EXITING
        if self.ws:
            await self.ws.close(code=1011)
        if self._conn and hasattr(self._conn, 'protocol'):
            await self._conn.__aexit__(exc_type, exc_val, exc_tb)
        self.ws = None
        if not self._handle_read_loop:
            self._log.error("CANCEL read_loop")
            await self._kill_read_loop()

    def _create_connection_kwargs(self):
        kwargs = {'close_timeout': 0.1}

        if self._proxy:
            proxy_parsed = urlparse(self._proxy)

            if proxy_parsed.scheme in ('http', 'https', 'socks5'):
                kwargs['proxy'] = self._proxy
            else:
                self._log.warning(f"Unsupported proxy scheme: {proxy_parsed.scheme}, proxy will be ignored")

        return kwargs

    async def connect(self):
        await self._before_connect()
        assert self._path
        ws_url = self._url + self._prefix + self._path

        connection_kwargs = self._create_connection_kwargs()
        self._conn = ws.connect(ws_url, **connection_kwargs)

        try:
            self.ws = await self._conn.__aenter__()
        except Exception as e:
            self._log.error(f"Failed to connect to {ws_url}: {e}")
            await self._reconnect()
            # the read loop owns the retries; without it nothing would ever wake recv()
            self._start_read_loop()
            return
        self.ws_state = WSListenerState.STREAMING
        self._reconnects = 0
        await self._after_connect()
        self._start_read_loop()

    def _start_read_loop(self):
        if not self._handle_read_loop:
            self._handle_read_loop = self._loop.call_soon_threadsafe(asyncio.create_task, self._read_loop())

    async def _kill_read_loop(self):
        self.ws_state = WSListenerState.EXITING
        while self._handle_read_loop:
            await asyncio.sleep(0.1)

    async def _before_connect(self):
        pass

    async def _after_connect(self):
        pass

    def _handle_message(self, evt):
        if self._is_binary:
            try:
                evt = gzip.decompress(evt)
            except (ValueError, OSError):
                return None
        try:
            return json.loads(evt)
        except ValueError:
            self._log.debug(f'error parsing evt json:{evt}')
            return None

    async def _read_loop(self):
        try:
            while True:
                try:
                    while self.ws_state == WSListenerState.RECONNECTING:
                        await self._run_reconnect()

                    if self.ws_state == WSListenerState.EXITING:
                        self._log.debug(f"_read_loop {self._path} break for {self.ws_state}")
                        break
                    elif self.ws.state == ws.protocol.State.CLOSING:
                        await asyncio.sleep(0.1)
                        continue
                    elif self.ws.state == ws.protocol.State.CLOSED:
                        await self._reconnect()
                    elif self.ws_state == WSListenerState.STREAMING:
                        assert self.ws
                        res = await asyncio.wait_for(self.ws.recv(), timeout=self.TIMEOUT)
                        res = self._handle_message(res)
                        if res:
                            if self._queue.qsize() >= self.MAX_QUEUE_SIZE:
                                # The consumer is far behind. Messages already queued are kept,
                                # this socket is closed and the consumer gets the
                                # forced_reconnect sentinel after them, so the listener dials a
                                # new connection as soon as it has caught up instead of waiting
                                # TIMEOUT on a socket nobody reads.
                                self._log.warning(f"Queue overflow {self.MAX_QUEUE_SIZE}, reconnecting "
                                                  f"{self._path[:80]}")
                                await self.force_disconnect()
                                break
                            self._queue.put_nowait(res)
                except asyncio.TimeoutError:
                    # Liveness is judged here, on what the socket delivers before any
                    # filtering: a kline stream pushes forming candles all the time.
                    self._log.error(f"no message in {self.TIMEOUT} seconds, reconnecting {self._path[:80]}")
                    await self.force_disconnect()
                    break
                except asyncio.CancelledError as e:
                    self._log.debug(f"cancelled error {e}")
                    break
                except asyncio.IncompleteReadError as e:
                    self._log.debug(f"incomplete read error ({e})")
                except ConnectionClosedError as e:
                    self._log.debug(f"connection close error ({e})")
                except gaierror as e:
                    self._log.debug(f"DNS Error ({e})")
                except BinanceWebsocketUnableToConnect as e:
                    self._log.debug(f"BinanceWebsocketUnableToConnect ({e})")
                    break
                except Exception as e:
                    self._log.debug(f"Unknown exception ({e})")
                    continue
        finally:
            self._handle_read_loop = None
            self._reconnects = 0
            # recv() has no timeout: whatever ended this loop, the consumer must hear of it
            self._queue_forced_reconnect()

    async def _run_reconnect(self):
        await self.before_reconnect()
        if self._reconnects < self.MAX_RECONNECTS:
            reconnect_wait = self._get_reconnect_wait(self._reconnects)
            self._log.debug(f"websocket reconnecting. {self.MAX_RECONNECTS - self._reconnects} reconnects left - "
                            f"waiting {reconnect_wait}")
            await asyncio.sleep(reconnect_wait)
            await self.connect()
        else:
            self._log.error(f'Max reconnections {self.MAX_RECONNECTS} reached:')
            raise BinanceWebsocketUnableToConnect

    async def recv(self):
        """Next queued message. Waits as long as it takes: a subclass may queue far fewer
        messages than the socket delivers (one closed candle per symbol and bar), so a
        quiet queue says nothing about the connection. The read loop watches the socket
        and queues ``forced_reconnect`` whenever it stops."""
        return await self._queue.get()

    def _queue_forced_reconnect(self):
        if not self._reconnect_queued:
            self._reconnect_queued = True
            self._queue.put_nowait({'e': 'forced_reconnect'})

    async def force_disconnect(self):
        """Close the socket and unblock ``recv`` so the listener can dial a new one.

        ``reconnect()`` on the listener is only noticed between receives, and ``recv``
        waits without a timeout, so this closes the socket and queues the
        ``forced_reconnect`` sentinel behind the messages already waiting.
        """
        self.ws_state = WSListenerState.EXITING
        if self.ws is not None:
            try:
                await self.ws.close(code=1011)
            except Exception:
                pass
        self._queue_forced_reconnect()

    async def _wait_for_reconnect(self):
        while self.ws_state != WSListenerState.STREAMING and self.ws_state != WSListenerState.EXITING:
            await asyncio.sleep(0.1)

    def _get_reconnect_wait(self, attempts: int) -> int:
        expo = 2 ** attempts
        return round(random() * min(self.MAX_RECONNECT_SECONDS, expo - 1) + 1)

    async def before_reconnect(self):
        if self.ws and self._conn:
            await self._conn.__aexit__(None, None, None)
            self.ws = None
        self._reconnects += 1

    def _no_message_received_reconnect(self):
        self._log.debug('No message received, reconnecting')
        self.ws_state = WSListenerState.RECONNECTING

    async def _reconnect(self):
        self.ws_state = WSListenerState.RECONNECTING
