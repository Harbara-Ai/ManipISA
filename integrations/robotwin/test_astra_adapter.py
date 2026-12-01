"""Astra metering, same-seed scope and safety-boundary regressions; no model calls."""
import importlib.util
import json
from pathlib import Path
import unittest
from astra_policy import usage_fields
from astra_metering import account

ROOT = Path(__file__).resolve().parent


def sent(second, success='true'):
    return {'event.name': 'codex.websocket_request', 'success': success,
            'event.timestamp': f'1970-01-01T00:00:{second:02}Z'}


def response(second, effort='high'):
    return {'event.name': 'codex.sse_event', 'event.kind': 'response.completed',
            'event.timestamp': f'1970-01-01T00:00:{second:02}Z', 'model': 'gpt-6-astra',
            'model_reasoning_effort': effort, 'input_token_count': '100', 'output_token_count': '30',
            'cached_token_count': '64', 'reasoning_token_count': '20'}


class AstraTests(unittest.TestCase):
    def test_native_delivery_excludes_racing_prewarm(self):
        r=account([sent(4),response(5,None),{'event.name':'codex.user_prompt',
                  'event.timestamp':'1970-01-01T00:00:06Z'},sent(7),response(8)],3)
        self.assertTrue(r['requests_complete']);self.assertEqual(r['native_total_tokens'],130)
        self.assertEqual(r['setup_response_count'],1);self.assertEqual(r['native_model_requests'],1)
    def test_native_usage_includes_reasoning_once(self):
        r = usage_fields({'inputTokens': 100, 'outputTokens': 30, 'totalTokens': 130,
                          'cachedInputTokens': 64, 'reasoningOutputTokens': 20})
        self.assertEqual(r['total_tokens'], 130)
        self.assertEqual(r['prompt_cache_miss_tokens'], 36)

    def test_invalid_native_total_rejected(self):
        with self.assertRaises(RuntimeError):
            usage_fields({'inputTokens': 100, 'outputTokens': 30, 'totalTokens': 150,
                          'cachedInputTokens': 0, 'reasoningOutputTokens': 20})

    def test_prewarm_separate_from_task(self):
        r = account([sent(1), response(2,None), sent(4), response(5)], 3)
        self.assertEqual(r['native_model_requests'], 1)
        self.assertEqual(r['native_total_tokens'], 130)
        self.assertEqual(r['setup_input_tokens'], 100)

    def test_helper_generations_are_counted(self):
        r = account([sent(4), response(5), sent(6), response(7)], 3)
        self.assertEqual(r['native_model_requests'], 2)
        self.assertEqual(r['native_total_tokens'], 260)

    def test_unfinished_transport_keeps_total_unknown(self):
        r = account([sent(4), response(5), sent(6)], 3)
        self.assertIsNone(r['native_total_tokens'])
        self.assertEqual(r['returned_usage_subtotal']['native_total_tokens'], 130)
        self.assertFalse(r['requests_complete'])

    def test_failed_retry_is_not_silently_dropped(self):
        r = account([sent(4,'false'), sent(5), response(6)], 3)
        self.assertEqual(r['transport_attempts'], 2)
        self.assertEqual(r['transport_errors'], 1)
        self.assertIsNone(r['native_total_tokens'])

    def test_wrong_effort_cannot_claim_complete_usage(self):
        r = account([sent(4), response(5,'medium')], 3)
        self.assertFalse(r['returned_response_tokens_complete'])
        self.assertIsNone(r['native_total_tokens'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
