import importlib.util
from pathlib import Path
import unittest
from test_astra_adapter import sent,response

s=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('audit-astra-batch.py'))
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)

class AuditTests(unittest.TestCase):
    def test_prewarm_starts_after_host_submission_before_native_delivery(self):
        r=a.reconcile([sent(4),response(5,None),{'event.name':'codex.user_prompt',
                      'event.timestamp':'1970-01-01T00:00:06Z'},sent(7),response(8)],3)
        self.assertTrue(r['complete']);self.assertEqual(r['total_tokens'],130)
        self.assertEqual(r['setup_responses'],1);self.assertEqual(r['model_requests'],1)
    def test_prewarm_completes_after_task_start(self):
        r=a.reconcile([sent(1),response(4,None),sent(5),response(6)],3)
        self.assertTrue(r['complete']);self.assertEqual(r['total_tokens'],130)
        self.assertEqual(r['setup_responses'],1);self.assertEqual(r['model_requests'],1)

    def test_unfinished_last_request_unknown_total(self):
        r=a.reconcile([sent(1),response(2,None),sent(4),response(5),sent(6)],3)
        self.assertFalse(r['complete']);self.assertIsNone(r['total_tokens'])
        self.assertEqual(r['returned_subtotal']['total_tokens'],130)

    def test_retries_without_exported_usage_cannot_be_complete(self):
        r=a.reconcile([sent(4,'false'),sent(5),response(6)],3)
        self.assertFalse(r['complete']);self.assertEqual(r['model_requests'],2)

    def test_overlapping_ambiguous_stream_is_not_paired(self):
        r=a.reconcile([sent(4),sent(5),response(6),response(7)],3)
        self.assertFalse(r['serial_stream_paired']);self.assertIsNone(r['total_tokens'])

    def test_wrong_effort_not_admitted(self):
        self.assertFalse(a.reconcile([sent(4),response(5,'medium')],3)['complete'])

    def test_missing_usage_not_zero_filled(self):
        d=response(5);del d['output_token_count']
        self.assertIsNone(a.reconcile([sent(4),d],3)['total_tokens'])

if __name__=='__main__':unittest.main(verbosity=2)
