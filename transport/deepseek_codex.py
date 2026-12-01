"""Explicit opt-in provider; the default Astra transport remains unchanged."""
from pathlib import Path
from urllib.parse import urlsplit


def provider_overrides(settings):
    if (settings['model'], settings['reasoning_effort']) != ('deepseek-flash', 'high'):
        raise ValueError('File-ID provider requires deepseek-flash/high')
    url = settings.get('deepseek_proxy_url', '')
    parsed = urlsplit(url)
    if parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', '::1') or not parsed.port:
        raise ValueError('A started loopback file-ID proxy is required')
    return {
        'model_provider': 'manipisa_deepseek_fileids',
        'model_providers.manipisa_deepseek_fileids.name': 'DeepSeek file-ID Responses',
        'model_providers.manipisa_deepseek_fileids.base_url': url,
        'model_providers.manipisa_deepseek_fileids.wire_api': 'responses',
        'model_providers.manipisa_deepseek_fileids.env_key': 'DEEPSEEK_API_KEY',
        'model_providers.manipisa_deepseek_fileids.requires_openai_auth': False,
        'model_providers.manipisa_deepseek_fileids.supports_websockets': False,
        'model_providers.manipisa_deepseek_fileids.request_max_retries': 1,
        'model_providers.manipisa_deepseek_fileids.stream_max_retries': 1,
        'model_providers.manipisa_deepseek_fileids.stream_idle_timeout_ms': 45000,
        'features.unbounded_connection_retries': False,
        'model_catalog_json': str(Path(__file__).with_name('deepseek_codex_catalog.json')),
    }
