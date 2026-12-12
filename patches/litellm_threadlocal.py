"""Give every thread its own LiteLLM HTTPHandler (own httpx connection pool).

Why: under LOTUS's 256-thread batch_completion, the shared httpx/httpcore pool occasionally hands one
connection to two requests at once; one thread then closes it while the other is mid-request, which
surfaces as httpx.ReadError [Errno 9] Bad file descriptor, or as a request that never returns (hang).
Enabled from semceb.run when SEMCEB_LITELLM_THREAD_LOCAL=1 (set in .env).
"""

import threading
import litellm
from litellm.llms.custom_httpx import http_handler as _hh
from litellm.llms.custom_httpx import llm_http_handler as _llm_hh

_local = threading.local()
_orig_get = _hh._get_httpx_client


def _thread_local_httpx_client(params=None):
    key = repr(sorted((params or {}).items()))
    cache = getattr(_local, "clients", None)
    if cache is None:
        cache = _local.clients = {}
    client = cache.get(key)
    if client is None:
        handler_params = {
            k: v for k, v in (params or {}).items() if k != "disable_aiohttp_transport"
        }
        client = cache[key] = (
            _hh.HTTPHandler(**handler_params)
            if handler_params
            else _hh.HTTPHandler(timeout=_hh._default_cached_client_timeout())
        )
    return client


_hh._get_httpx_client = _thread_local_httpx_client
# modules that imported the function by name
for mod in (_llm_hh,):
    if hasattr(mod, "_get_httpx_client"):
        mod._get_httpx_client = _thread_local_httpx_client
