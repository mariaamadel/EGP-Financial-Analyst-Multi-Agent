"""CapitalTrust EGP Oracle - MCP server (stdio) exposing fetch_egp_rate."""

import datetime
import os
from typing import Any, Dict

from mcp.server.fastmcp import FastMCP

mcp = FastMCP(
    name="CapitalTrust_EGP_Oracle",
    description="MCP server providing authoritative financial data tools for CapitalTrust Securities.",
)

# Reference rates used when no live endpoint is configured. Illustrative, never
# presented as a live quote: the response carries source=CBE_MOCK.
_REFERENCE_RATES = {"USD": 47.85, "EUR": 51.90, "GBP": 60.40, "SAR": 12.76, "AED": 13.03}


@mcp.tool()
def fetch_egp_rate(base_currency: str = "USD") -> Dict[str, Any]:
    """Retrieve the EGP exchange rate for a base currency.

    Args:
        base_currency: Currency ticker to compare against EGP (USD, EUR, GBP, SAR, AED).

    Returns:
        base, target, rate, source and last_updated (UTC ISO-8601). On an
        unsupported currency, an error object listing the supported codes.
    """
    base = (base_currency or "USD").upper().strip()
    endpoint = os.getenv("CAPITALTRUST_FX_ENDPOINT", "")
    if endpoint:
        try:
            import requests

            response = requests.get(endpoint, params={"base": base, "target": "EGP"}, timeout=5)
            response.raise_for_status()
            payload = response.json()
            return {
                "base": base,
                "target": "EGP",
                "rate": float(payload["rate"]),
                "source": "CBE_API",
                "last_updated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }
        except Exception as error:
            return {"error": f"live FX endpoint unavailable: {type(error).__name__}",
                    "base": base, "target": "EGP"}

    rate = _REFERENCE_RATES.get(base)
    if rate is None:
        return {"error": f"unsupported base currency {base!r}", "supported": sorted(_REFERENCE_RATES)}
    return {
        "base": base,
        "target": "EGP",
        "rate": rate,
        "source": "CBE_MOCK",
        "last_updated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


if __name__ == "__main__":
    mcp.run()
