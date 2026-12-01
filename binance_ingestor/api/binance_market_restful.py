from typing import Tuple
from abc import ABC, abstractmethod

from binance_ingestor.markets import VENUE_CM, VENUE_SPOT, VENUE_UM, venue_of

from .restful_basics import BinanceBaseApi, proxy


class BinanceBaseMarketApi(ABC, BinanceBaseApi):

    @abstractmethod
    async def aioreq_time_and_weight(self) -> Tuple[int, int]:
        pass

    @abstractmethod
    async def aioreq_klines(self, **kwargs) -> list:
        pass

    @abstractmethod
    async def aioreq_exchange_info(self) -> dict:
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

    async def aioreq_exchange_info(self) -> dict:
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

    async def aioreq_exchange_info(self) -> dict:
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
    PRODUCTS_URL = 'https://www.binance.com/bapi/asset/v2/public/asset-service/product/get-products'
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

    async def aioreq_exchange_info(self):
        url = f'{self.PREFIX}/v3/exchangeInfo'
        return await self._aio_get(url, None)

    async def aioreq_products(self) -> list:
        """The product list behind binance.com's markets page: one entry per trading pair,
        with the ``tags`` Binance files it under. Not part of the documented API."""
        return (await self._aio_get(self.PRODUCTS_URL, {'includeEtf': 'true'}))['data']


def create_binance_market_api(type_, session) -> BinanceBaseMarketApi:
    try:
        venue = venue_of(type_)
    except ValueError:
        raise ValueError(f'Trade type {type_} not supported for Binance market API')
    return {VENUE_SPOT: BinanceMarketSpotApi, VENUE_UM: BinanceMarketUMFapi, VENUE_CM: BinanceMarketCMDapi}[venue](session)
