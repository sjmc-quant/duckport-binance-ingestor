"""Markets: DATA_SOURCES validation, the usdt_perp / others_perp split, and the exginfo
writes that two instances of the plugin share.

Run with ``PYTHONPATH=. pytest tests``.
"""
import asyncio
import inspect
import math
import os
import subprocess
import sys

import pandas as pd
import pyarrow as pa
import pytest

from binance_ingestor.bus import TRADE_TYPE_MAP
from binance_ingestor.component.candle_fetcher import BinanceFetcher
from binance_ingestor.component.candle_listener import CANDLE_FIELDS, KLINE_COLUMNS, CandleListener, candles_to_frame
from binance_ingestor.api.binance_market_restful import BinanceMarketSpotApi
from binance_ingestor.api.exceptions import BinanceAPIException
from binance_ingestor.data_jobs import DataJobs, WebsocketsDataJobs
from binance_ingestor.duckport_client import DuckportClient
from binance_ingestor.hist.data_lister import get_download_prefix
from binance_ingestor.markets import (
    KLINE_MARKETS, parse_data_sources, select_archive_symbols, venue_of,
)


# ── DATA_SOURCES ──────────────────────────────────────────────────────

@pytest.mark.parametrize("raw, expected", [
    ("usdt_perp,usdt_spot", ("usdt_perp", "usdt_spot")),
    ("usdt_spot, usdt_perp", ("usdt_perp", "usdt_spot")),      # processing order, not input order
    ("usdt_perp", ("usdt_perp",)),
    ("usdt_spot", ("usdt_spot",)),
    ("others_perp", ("others_perp",)),
    ("", ()),
    (" , ", ()),
])
def test_data_sources_accepted(raw, expected):
    assert parse_data_sources(raw) == expected


@pytest.mark.parametrize("raw", ["usdt_perp,others_perp", "others_perp,usdt_spot",
                                 "usdt_perp,usdt_spot,others_perp"])
def test_usdt_and_other_markets_cannot_share_an_instance(raw):
    with pytest.raises(ValueError, match="不能同时包含"):
        parse_data_sources(raw)


@pytest.mark.parametrize("raw", ["usdc_perp", "usdt_perp,coin_perp", "USDT_PERP", "others"])
def test_unknown_market_is_an_error_not_ignored(raw):
    with pytest.raises(ValueError, match="未知市场"):
        parse_data_sources(raw)


@pytest.mark.parametrize("entry", ["binance_ingestor.main", "binance_ingestor.loadhist"])
def test_both_entry_points_reject_a_mixed_instance_before_connecting(entry, tmp_path):
    """The address points nowhere: a connection attempt would fail differently."""
    env = dict(os.environ, DATA_SOURCES="usdt_perp,others_perp", INGESTOR_ENV_FILE=str(tmp_path / "none.env"),
               DUCKPORT_LISTEN_ADDR="127.0.0.1:1", PYTHONPATH=os.getcwd())
    proc = subprocess.run([sys.executable, "-c", f"import {entry} as m; m.main()"],
                          env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert "不能同时包含" in proc.stderr
    assert "Cannot reach" not in proc.stderr + proc.stdout


# ── symbol split ──────────────────────────────────────────────────────

def um_info(symbol, quote, contract="PERPETUAL", status="TRADING"):
    """One /fapi/v1/exchangeInfo symbol entry, reduced to what the parser reads."""
    return {"symbol": symbol, "contractType": contract, "underlyingType": "COIN", "status": status,
            "baseAsset": symbol[:3], "quoteAsset": quote, "marginAsset": quote,
            "filters": [{"filterType": "PRICE_FILTER", "tickSize": "0.1"},
                        {"filterType": "LOT_SIZE", "stepSize": "0.001"},
                        {"filterType": "MIN_NOTIONAL", "notional": "5"}]}


UM_EXCHANGE_INFO = [
    um_info("BTCUSDT", "USDT"),
    um_info("XAUUSDT", "USDT", contract="TRADIFI_PERPETUAL"),
    um_info("BTCUSDT_261225", "USDT", contract="CURRENT_QUARTER"),
    um_info("OLDUSDT", "USDT", status="SETTLING"),
    um_info("BTCUSDC", "USDC"),
    um_info("ETHUSDC", "USDC"),
    um_info("BTCUSD1", "USD1"),
    um_info("SPCXUSD1", "USD1", contract="TRADIFI_PERPETUAL"),
    um_info("BTCU", "U"),
    um_info("ETHBTC", "BTC"),
    um_info("OLDUSDC", "USDC", status="SETTLING"),
    um_info("BTCUSDC_261225", "USDC", contract="CURRENT_QUARTER"),
]


def parsed(market):
    fetcher = BinanceFetcher(market, session=None)
    return {i["symbol"]: fetcher.syminfo_parse_func(i) for i in UM_EXCHANGE_INFO}


def test_usdt_perp_symbols_are_what_they_were():
    assert sorted(TRADE_TYPE_MAP["usdt_perp"][0](parsed("usdt_perp"))) == ["BTCUSDT", "XAUUSDT"]


def test_others_perp_takes_every_other_quote():
    assert sorted(TRADE_TYPE_MAP["others_perp"][0](parsed("others_perp"))) == [
        "BTCU", "BTCUSD1", "BTCUSDC", "ETHBTC", "ETHUSDC", "SPCXUSD1"]


def test_the_two_perp_markets_split_the_trading_perpetuals():
    usdt = set(TRADE_TYPE_MAP["usdt_perp"][0](parsed("usdt_perp")))
    others = set(TRADE_TYPE_MAP["others_perp"][0](parsed("others_perp")))
    trading_perps = {i["symbol"] for i in UM_EXCHANGE_INFO
                     if i["status"] == "TRADING" and "PERPETUAL" in i["contractType"]}
    assert not usdt & others
    assert usdt | others == trading_perps


@pytest.mark.parametrize("market", ["usdt_perp", "others_perp"])
def test_exginfo_rows_carry_the_market_being_fetched(market):
    """The row's market used to be the constant 'usdt_perp' for every USD-M symbol."""
    assert {row["market"] for row in parsed(market).values()} == {market}


def test_spot_rows_keep_their_market():
    info = {"symbol": "BTCUSDT", "status": "TRADING", "baseAsset": "BTC", "quoteAsset": "USDT",
            "filters": [], "permissionSets": []}
    assert BinanceFetcher("usdt_spot", session=None).syminfo_parse_func(info)["market"] == "usdt_spot"


def test_unknown_market_has_no_venue():
    with pytest.raises(ValueError):
        venue_of("usdc_perp")
    with pytest.raises(ValueError):
        BinanceFetcher("usdc_perp", session=None)


# ── archive index (loadhist) ──────────────────────────────────────────

ARCHIVE_UM = ["BTCUSDT", "1000SHIBUSDT", "BTCUSDC", "MATICUSDC", "BTCUSD1", "BTCU", "ETHBTC", "BTCBUSD",
              "BTCUSDT_210326", "BTCBUSD_210129", "BNXUSDTSETTLED", "AERGOUSDTSETTLEDSETTLED"]


def test_archive_symbols_usdt_perp_unchanged():
    assert select_archive_symbols("usdt_perp", ARCHIVE_UM) == {"BTCUSDT", "1000SHIBUSDT"}


def test_archive_symbols_others_perp():
    """Delivery contracts and SETTLED leftovers belong to neither market."""
    assert select_archive_symbols("others_perp", ARCHIVE_UM) == {
        "BTCUSDC", "MATICUSDC", "BTCUSD1", "BTCU", "ETHBTC", "BTCBUSD"}


def test_archive_markets_do_not_overlap():
    assert not select_archive_symbols("usdt_perp", ARCHIVE_UM) & select_archive_symbols("others_perp", ARCHIVE_UM)


@pytest.mark.parametrize("market, path", [("usdt_perp", "data/futures/um"), ("others_perp", "data/futures/um"),
                                          ("usdt_spot", "data/spot")])
def test_archive_prefix_follows_the_venue(market, path):
    assert get_download_prefix(market, "klines", "daily", None, "1m") == f"{path}/daily/klines/"
    assert get_download_prefix(market, "klines", "monthly", "btcusdc", "1m") == f"{path}/monthly/klines/BTCUSDC/1m/"


# ── exginfo writes ────────────────────────────────────────────────────

class RecordingClient(DuckportClient):
    """DuckportClient without a server: records what it would send."""

    def __init__(self):
        self.schema = "data"
        self.interval = "1m"
        self.ingestor = "test"
        self.max_lag_seconds = 900
        self.sent = []

    def execute(self, sql):
        self.sent.append(("execute", sql))
        return {}

    def _query(self, sql):
        return pa.table({"cols": pa.array([None], pa.string())})      # no such table yet

    def execute_transaction(self, statements):
        self.sent.append(("tx", list(statements)))
        return {}

    def append(self, schema, table, data):
        self.sent.append(("append", table, data.num_rows))
        return {}


def exginfo_df(market, symbols):
    return pd.DataFrame([{
        "market": market, "symbol": s, "status": "TRADING", "base_asset": s[:3], "quote_asset": "X",
        "price_tick": "0.1", "lot_size": "0.001", "min_notional_value": "5", "contract_type": "PERPETUAL",
        "margin_asset": "X", "pre_market": None, "underlying_type": "COIN"} for s in symbols])


def test_each_market_refreshes_exginfo_through_its_own_staging_table():
    """A shared staging table let one instance's TRUNCATE / INSERT hit the other's rows."""
    client = RecordingClient()
    client.save_exginfo(exginfo_df("usdt_perp", ["BTCUSDT"]), "usdt_perp")
    client.save_exginfo(exginfo_df("others_perp", ["BTCUSDC", "BTCU"]), "others_perp")
    text = {m: " ".join(str(x) for x in client.sent[i * 3:(i + 1) * 3])
            for i, m in enumerate(["usdt_perp", "others_perp"])}
    assert "_staging_exginfo_usdt_perp" in text["usdt_perp"]
    assert "_staging_exginfo_others_perp" not in text["usdt_perp"]
    assert "_staging_exginfo_others_perp" in text["others_perp"]
    assert "_staging_exginfo_usdt_perp" not in text["others_perp"]
    for market, sent in text.items():
        assert f"DELETE FROM data.exginfo WHERE market = '{market}'" in sent
        assert "_staging_exginfo " not in sent and "_staging_exginfo\"" not in sent


def test_init_schema_creates_only_the_enabled_markets():
    client = RecordingClient()
    client.init_schema(markets=list(KLINE_MARKETS), interval="1m", data_sources={"others_perp"},
                       start_date="2024-01-01")
    ddl = " ".join(client.sent[0][1])
    assert "CREATE TABLE IF NOT EXISTS data.others_perp_1m" in ddl
    assert "CREATE TABLE _staging_exginfo_others_perp" in ddl
    assert "usdt_perp" not in ddl and "usdt_spot" not in ddl
    specs = " ".join(client.sent[1][1])
    assert "'others_perp_1m'" in specs and "'exginfo'" in specs


# ── zero-volume candles ───────────────────────────────────────────────

def ws_item(symbol, volume, quote_volume):
    candle = (pd.Timestamp("2026-11-05 01:39:00", tz="UTC"), 1.0, 1.0, 1.0, 1.0, volume, quote_volume, 2, 1.0, 2.5)
    return {"data": candle, "symbol": symbol}


def test_websocket_zero_volume_candle_has_null_avg_price():
    """REST and loadhist store NULL for a candle without trades; the websocket path wrote 0."""
    df = candles_to_frame({"BTCU": ws_item("BTCU", 0.0, 0.0)})
    assert math.isnan(df["avg_price"].iloc[0])
    table = pa.Table.from_pandas(df, preserve_index=False)
    assert table["avg_price"].null_count == 1


def test_websocket_traded_candle_keeps_its_avg_price():
    df = candles_to_frame({"BTCUSDC": ws_item("BTCUSDC", 4.0, 10.0)})
    assert df["avg_price"].iloc[0] == 2.5


def test_listener_queues_a_parsed_tuple_and_the_batch_becomes_one_frame():
    """One closed push -> one plain tuple on the queue; a bar's items -> a single frame.
    (A one-row DataFrame per symbol cost seconds per close on a slow host.)"""
    que = asyncio.Queue()
    listener = CandleListener("usdt_perp", ["BTCUSDT", "ETHUSDT"], "5m", que)
    for symbol, close in (("BTCUSDT", "97000.5"), ("ETHUSDT", "3600.25")):
        listener.handle_candle_data({"data": {"e": "kline", "s": symbol, "k": {
            "t": 1764736200000, "o": "1", "h": "2", "l": "0.5", "c": close, "v": "4", "q": "10", "n": 7,
            "V": "1", "Q": "2.5", "x": True}}})
    listener.handle_candle_data({"data": {"e": "kline", "s": "BTCUSDT", "k": {"t": 1764736500000, "x": False}}})
    items = [que.get_nowait() for _ in range(que.qsize())]
    assert len(items) == 2
    open_time = pd.Timestamp(1764736200000, unit="ms", tz="UTC")
    assert isinstance(items[0]["data"], tuple) and len(items[0]["data"]) == len(CANDLE_FIELDS)
    assert items[0]["run_time"] == open_time + pd.Timedelta(minutes=5)

    df = candles_to_frame({item["symbol"]: item for item in items})
    assert list(df.columns) == list(KLINE_COLUMNS)
    assert list(df["symbol"]) == ["BTCUSDT", "ETHUSDT"]
    assert (df["open_time"] == open_time).all()
    assert list(df["close"]) == [97000.5, 3600.25]
    assert list(df["trade_num"]) == [7, 7] and df["trade_num"].dtype == "int64"
    assert list(df["avg_price"]) == [2.5, 2.5]


# ── spot exchangeInfo: trading symbols only on the per-bar path ───────────────

class FakeSpotApi(BinanceMarketSpotApi):
    def __init__(self, refuse_status=None):
        self.calls, self.refuse_status = [], refuse_status

    async def _aio_get(self, url, params):
        self.calls.append(params)
        if params and self.refuse_status:
            response = type("R", (), {"text": ""})()
            raise BinanceAPIException(response, self.refuse_status, '{"code": -1104, "msg": "not all sent parameters were read"}')
        return {"symbols": []}


def test_spot_exchange_info_can_ask_for_trading_symbols_only():
    api = FakeSpotApi()
    asyncio.run(api.aioreq_exchange_info(trading_only=True))
    asyncio.run(api.aioreq_exchange_info())
    assert api.calls == [{"symbolStatus": "TRADING"}, None]


def test_spot_exchange_info_falls_back_when_the_parameter_is_refused():
    api = FakeSpotApi(refuse_status=400)
    assert asyncio.run(api.aioreq_exchange_info(trading_only=True)) == {"symbols": []}
    assert api.calls == [{"symbolStatus": "TRADING"}, None]

    limited = FakeSpotApi(refuse_status=429)      # not a refusal of the parameter: no second request
    with pytest.raises(BinanceAPIException):
        asyncio.run(limited.aioreq_exchange_info(trading_only=True))
    assert limited.calls == [{"symbolStatus": "TRADING"}]


def test_only_the_per_bar_save_asks_for_trading_symbols_only():
    asked = []

    class Fetcher:
        async def get_exchange_info(self, trading_only=False):
            asked.append(trading_only)
            return {}

    jobs = WebsocketsDataJobs.__new__(WebsocketsDataJobs)
    jobs._client = type("C", (), {"save_exginfo": lambda self, df, market: None})()
    jobs._asset_classifiers, jobs._settling, jobs.exginfo = {}, {}, {}
    asyncio.run(jobs.save_exginfo(Fetcher(), "usdt_spot"))
    assert asked == [True]
    assert "trading_only" not in inspect.getsource(DataJobs.init_history_data)   # startup classifier: complete answer
