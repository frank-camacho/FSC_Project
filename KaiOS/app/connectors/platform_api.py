import httpx
from typing import Optional
from ..config import settings

class PlatformAPI:
    def __init__(self, base: Optional[str] = None):
        self.base = base or settings.platform_api_base
        self._client = httpx.AsyncClient(timeout=10)

    async def query_metrics(self, token: str, device_id: str, metric: str, limit: int = 300):
        url = f"{self.base}/api/v1/metrics/query"
        params = {"device_id": device_id, "metric": metric, "limit": str(limit)}
        headers = {"Authorization": f"Bearer {token}"}
        r = await self._client.get(url, params=params, headers=headers)
        r.raise_for_status()
        return r.json()

    async def close(self):
        await self._client.aclose()
