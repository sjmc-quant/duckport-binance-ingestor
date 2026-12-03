from typing import Tuple
from abc import ABC, abstractmethod

from binance_ingestor.markets import VENUE_CM, VENUE_SPOT, VENUE_UM, venue_of

from binance_ingestor.utils.log_kit import logger

from .exceptions import BinanceAPIException
from .restful_basics import BinanceBaseApi, proxy


class BinanceBaseMarketApi(ABC, BinanceBaseApi):

    @abstractmethod
    async def aioreq_time_and_weight(self) -> Tuple[int, int]:
        pass

    @abstractmethod
    async def aioreq_klines(self, **kwargs) -> list:
        pass

    @abstractmethod
    async def aioreq_exchange_info(self, trading_only: bool = False) -> dict:
        """``trading_only`` lets a venue leave out symbols that are not trading, where
        its API can do that and nothing is lost by it. Others ignore it."""
        pass


class BinanceMarketUMFapi(BinanceBaseMarketApi):

    PREFIX = 'https://fapi.binance.com/fapi'
    WEIGHT_EFFICIENT_ONCE_CANDLES = 2
    MAX_MINUTE_WEIGHT = 2400

    async def aioreq_time_and_weight(self) -> Tuple[int, int]:
        url = f'{self.PREFIX}/v1/time'
        async with self.session.get(url, proxy=proxy) as resp:
            weight = int(resp.headers['X-MBX-USED-WEIGHT-1M'])
            timestamp = (await resp.json())['serverTime']
        return timestamp, weight

    async def aioreq_klines(self, **kwargs) -> list:
        url = f'{self.PREFIX}/v1/klines'
        return await self._aio_get(url, kwargs)

    async def aioreq_exchange_info(self, trading_only: bool = False) -> dict:
        # always complete: a contract being settled is not TRADING and is still needed
        url = f'{self.PREFIX}/v1/exchangeInfo'
        return await self._aio_get(url, None)

    async def aioreq_premium_index(self, **kwargs) -> list:
        url = f'{self.PREFIX}/v1/premiumIndex'
        return await self._aio_get(url, kwargs)

    async def aioreq_funding_rate(self, **kwargs):
        url = f'{self.PREFIX}/v1/fundingRate'
        return await self._aio_get(url, kwargs)

    async def aioreq_book_ticker(self, **kwargs):
        url = f'{self.PREFIX}/v1/ticker/bookTicker'
        return await self._aio_get(url, kwargs)


class BinanceMarketCMDapi(BinanceBaseMarketApi):

    PREFIX = 'https://dapi.binance.com/dapi'
    WEIGHT_EFFICIENT_ONCE_CANDLES = 2
    MAX_MINUTE_WEIGHT = 2400

    async def aioreq_time_and_weight(self) -> Tuple[int, int]:
        url = f'{self.PREFIX}/v1/time'
        async with self.session.get(url, proxy=proxy) as resp:
            weight = int(resp.headers['X-MBX-USED-WEIGHT-1M'])
            timestamp = (await resp.json())['serverTime']
        return timestamp, weight

    async def aioreq_klines(self, **kwargs) -> list:
        url = f'{self.PREFIX}/v1/klines'
        return await self._aio_get(url, kwargs)

    async def aioreq_exchange_info(self, trading_only: bool = False) -> dict:
        # always complete: a contract being settled is not TRADING and is still needed
        url = f'{self.PREFIX}/v1/exchangeInfo'
        return await self._aio_get(url, None)

    async def aioreq_premium_index(self, **kwargs) -> list:
        url = f'{self.PREFIX}/v1/premiumIndex'
        return await self._aio_get(url, kwargs)

    async def aioreq_funding_rate(self, **kwargs):
        url = f'{self.PREFIX}/v1/fundingRate'
        return await self._aio_get(url, kwargs)


class BinanceMarketSpotApi(BinanceBaseMarketApi):

    PREFIX = 'https://api.binance.com/api'
    WEIGHT_EFFICIENT_ONCE_CANDLES = 2
    MAX_MINUTE_WEIGHT = 6000

    async def aioreq_time_and_weight(self) -> Tuple[int, int]:
        url = f'{self.PREFIX}/v3/time'
        async with self.session.get(url, proxy=proxy) as resp:
            weight = int(resp.headers['X-MBX-USED-WEIGHT-1M'])
            timestamp = (await resp.json())['serverTime']
        return timestamp, weight

    async def aioreq_klines(self, **kwargs):
        url = f'{self.PREFIX}/v3/klines'
        return await self._aio_get(url, kwargs)

    async def aioreq_exchange_info(self, trading_only: bool = False):
        """The full answer is about 18 MB of JSON, two thirds of its symbols halted
        (``BREAK``). ``trading_only`` asks for the TRADING ones only, about 6 MB.
        ``permissionSets`` stays in: pre-market detection reads it."""
        url = f'{self.PREFIX}/v3/exchangeInfo'
        if trading_only:
            try:
                return await self._aio_get(url, {'symbolStatus': 'TRADING'})
            except BinanceAPIException as e:
                if e.status_code != 400:
                    raise
                # the parameter was refused: the complete answer serves just as well
                logger.warning(f'spot exchangeInfo: symbolStatus=TRADING refused ({e}), asking for everything')
        return await self._aio_get(url, None)


def create_binance_market_api(type_, session) -> BinanceBaseMarketApi:
    try:
        venue = venue_of(type_)
    except ValueError:
        raise ValueError(f'Trade type {type_} not supported for Binance market API')
    return {VENUE_SPOT: BinanceMarketSpotApi, VENUE_UM: BinanceMarketUMFapi, VENUE_CM: BinanceMarketCMDapi}[venue](session)
