"""Dashboard model catalog entries discovered from T3 Code (fork feature)."""

from __future__ import annotations

import asyncio
from typing import Any


async def fetch_t3code_models(config: Any) -> list[dict]:
    from mira.llm.t3code.models import format_t3code_model_spec
    from mira.llm.t3code.provider import T3CodeProvider

    provider = T3CodeProvider(config)
    snapshot = await asyncio.wait_for(provider.discover_capabilities(), timeout=15.0)
    out: list[dict] = []
    for prov in snapshot.available_providers():
        for model in prov.models:
            out.append(
                {
                    "value": format_t3code_model_spec(prov.provider_instance_id, model.id),
                    "label": f"{prov.display_name} · {model.display_label}",
                }
            )
    return out
