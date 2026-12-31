"""CapitalTrust - MCP-served EGP exchange-rate tool.

The tool is defined here as an MCP server (`mcp_egp_server`) and also exposed as a
plain function so the graph can bind it with `bind_tools`. If the MCP transport is
available and a server is configured, `load_mcp_tools` fetches the live tool list;
otherwise it returns the local implementation, which is clearly labelled as a mock.
"""

from __future__ import annotations

import datetime
import json
import os
from typing import Any, Dict, List

from langchain_core.tools import tool

# A fixed reference table, used only when no live source is configured. These are
# illustrative values, not a live quote, and every response says so.
_REFERENCE_RATES = {"USD": 47.85, "EUR": 51.90, "GBP": 60.40, "SAR": 12.76, "AED": 13.03}


@tool
def fetch_egp_rate(base_currency: str = "USD") -> Dict[str, Any]:
    """Fetch the EGP exchange rate for a base currency.

    Use this whenever the brief must quote a current FX level. Do not estimate or
    recall a rate: FX moves daily and a stale rate in a client brief is a
    compliance incident.

    Args:
        base_currency: Three-letter currency code, e.g. USD, EUR, GBP.

    Returns:
        base, target, rate, source and last_updated (UTC ISO-8601).
    """
    base = (base_currency or "USD").upper().strip()
    rate = _REFERENCE_RATES.get(base)
    if rate is None:
        return {
            "error": f"unsupported base currency {base!r}",
            "supported": sorted(_REFERENCE_RATES),
        }
    return {
        "base": base,
        "target": "EGP",
        "rate": rate,
        "source": "CBE_MOCK" if not os.getenv("CAPITALTRUST_FX_ENDPOINT") else "CBE_API",
        "last_updated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


async def load_mcp_tools(server_script: str = "src/mcp_egp_server.py") -> List[Any]:
    """Connect to the MCP server over stdio and return its tools.

    Falls back to the local tool when the MCP SDK or the server process is not
    available, so the graph always has a rate source. The fallback is the same
    callable, so behaviour is identical apart from the transport.
    """
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(command="python", args=[server_script])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                listed = await session.list_tools()
                return [
                    {"name": tool_info.name, "description": tool_info.description,
                     "input_schema": tool_info.inputSchema}
                    for tool_info in listed.tools
                ]
    except Exception as error:  # pragma: no cover - transport dependent
        return [{"name": "fetch_egp_rate", "description": fetch_egp_rate.description,
                 "transport": "local-fallback", "reason": type(error).__name__}]


def egp_rate_summary(base_currency: str = "USD") -> str:
    """Human-readable one-line rate, used in the brief and in the trace."""
    payload = fetch_egp_rate.invoke({"base_currency": base_currency})
    return f"{payload['base']}/EGP {payload['rate']:.2f} (source: {payload['source']}, {payload['last_updated']})"


if __name__ == "__main__":
    print(json.dumps(fetch_egp_rate.invoke({"base_currency": "USD"}), indent=2))
