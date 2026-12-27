import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from openai import APIConnectionError, BadRequestError
from flow_atlas.operations import observability
from flow_atlas.operations.provider_config import chat_call, fallback_providers


class ProviderFallbackTest(unittest.TestCase):
    def settings(self):
        return patch.dict(os.environ, {
            'CHAT_FALLBACK_PROVIDERS': json.dumps([{
                'name': 'backup', 'base_url': 'https://backup.example/v1',
                'model': 'backup-model', 'api_key_env': 'BACKUP_TEST_KEY',
            }]), 'BACKUP_TEST_KEY': 'secret',
        })

    def test_transport_failure_tries_backup_and_records_both_attempts(self):
        primary, backup = Mock(), Mock()
        primary.chat.completions.create.side_effect = APIConnectionError(request=httpx.Request('POST', 'https://example.com'))
        backup.chat.completions.create.return_value = SimpleNamespace(model='backup-model', usage=None, id='response')
        with self.settings(), tempfile.TemporaryDirectory() as root, patch('openai.OpenAI', return_value=backup):
            with observability.Trace(path=Path(root) / 'trace.sqlite') as trace:
                result = chat_call(primary, 'generation', 'create', model='primary', messages=[])
                trace.finish(status='answered')
            self.assertEqual([(e['provider'], e['status']) for e in trace.events], [('openai', 'error'), ('backup', 'ok')])
            self.assertEqual(result.model, 'backup-model')
            self.assertEqual(backup.chat.completions.create.call_args.kwargs['model'], 'backup-model')
            backup.close.assert_called_once()

    def test_bad_request_does_not_try_backup(self):
        primary = Mock()
        primary.chat.completions.create.side_effect = BadRequestError('invalid', response=httpx.Response(400, request=httpx.Request('POST', 'https://example.com')), body=None)
        with self.settings(), patch('openai.OpenAI') as backup:
            with self.assertRaises(BadRequestError):
                chat_call(primary, 'generation', 'create', model='primary', messages=[])
            backup.assert_not_called()

    def test_parse_preserves_response_schema_and_closes_backup(self):
        primary, backup = Mock(), Mock()
        primary.chat.completions.parse.side_effect = APIConnectionError(request=httpx.Request('POST', 'https://example.com'))
        with self.settings(), patch('openai.OpenAI', return_value=backup):
            chat_call(primary, 'route', 'parse', model='primary', response_format=dict, messages=[])
        self.assertIs(backup.chat.completions.parse.call_args.kwargs['response_format'], dict)
        backup.close.assert_called_once()

    def test_disabled_fallback_uses_primary_only(self):
        primary = Mock()
        with patch.dict(os.environ, {'CHAT_FALLBACK_PROVIDERS': '[]'}), patch('openai.OpenAI') as backup:
            self.assertIs(chat_call(primary, 'generation', 'create', model='primary'), primary.chat.completions.create.return_value)
            backup.assert_not_called()

    def test_invalid_configuration_rejected(self):
        for value in ['{}', '[{}]', 'null']:
            with self.subTest(value=value), patch.dict(os.environ, {'CHAT_FALLBACK_PROVIDERS': value}):
                with self.assertRaises(ValueError):
                    list(fallback_providers())

    def test_all_providers_fail_and_backup_is_closed(self):
        primary, backup = Mock(), Mock()
        failure = APIConnectionError(request=httpx.Request('POST', 'https://example.com'))
        primary.chat.completions.create.side_effect = failure
        backup.chat.completions.create.side_effect = failure
        with self.settings(), patch('openai.OpenAI', return_value=backup):
            with self.assertRaises(APIConnectionError):
                chat_call(primary, 'generation', 'create', model='primary')
        backup.close.assert_called_once()

    def test_rate_limit_and_server_errors_try_backup(self):
        from openai import APIStatusError
        for status in (408, 429, 500, 503):
            primary, backup = Mock(), Mock()
            primary.chat.completions.create.side_effect = APIStatusError(
                "unavailable", response=httpx.Response(status, request=httpx.Request("POST", "https://example.com")), body=None)
            with self.subTest(status=status), self.settings(), patch("openai.OpenAI", return_value=backup):
                self.assertIs(chat_call(primary, "generation", "create", model="primary"), backup.chat.completions.create.return_value)

    def test_custom_provider_named_openai_remains_unpriced(self):
        primary, backup = Mock(), Mock()
        primary.chat.completions.create.side_effect = APIConnectionError(request=httpx.Request("POST", "https://example.com"))
        backup.chat.completions.create.return_value = SimpleNamespace(model="gpt-4.1-mini", usage=None, id="response")
        with self.settings():
            settings = json.loads(os.environ["CHAT_FALLBACK_PROVIDERS"])
            settings[0]["name"] = "openai"
            with patch.dict(os.environ, {"CHAT_FALLBACK_PROVIDERS": json.dumps(settings)}), tempfile.TemporaryDirectory() as root, patch("openai.OpenAI", return_value=backup):
                with observability.Trace(path=Path(root) / "trace.sqlite") as trace:
                    chat_call(primary, "generation", "create", model="primary")
                    trace.finish(status="answered")
                self.assertEqual(trace.events[-1]["provider"], "custom")

    def test_healthy_primary_does_not_need_backup_credentials(self):
        primary = Mock()
        with self.settings(), patch.dict(os.environ, {'BACKUP_TEST_KEY': ''}):
            self.assertIs(chat_call(primary, 'generation', 'create', model='primary'), primary.chat.completions.create.return_value)

    def test_expired_plan_budget_does_not_start_provider_call(self):
        from flow_atlas.operations import provider_config
        primary = Mock()
        token = provider_config._chat_deadline.set(10)
        try:
            with patch.object(provider_config.time, 'monotonic', return_value=11):
                with self.assertRaises(TimeoutError):
                    chat_call(primary, 'generation', 'create', model='primary')
        finally:
            provider_config._chat_deadline.reset(token)
        primary.chat.completions.create.assert_not_called()

    def test_plan_budget_prevents_late_success_and_resets_context(self):
        from flow_atlas.operations import provider_config
        primary = Mock()
        @provider_config.chat_time_budget(5)
        def run():
            return chat_call(primary, 'generation', 'create', model='primary')
        with patch.object(provider_config.time, 'monotonic', side_effect=[0, 1, 6]):
            with self.assertRaises(TimeoutError):
                run()
        self.assertIsNone(provider_config._chat_deadline.get())
        self.assertEqual(primary.chat.completions.create.call_args.kwargs['timeout'], 4)

    def test_successful_first_backup_does_not_need_second_backup_key(self):
        primary, backup = Mock(), Mock()
        primary.chat.completions.create.side_effect = APIConnectionError(request=httpx.Request("POST", "https://example.com"))
        with self.settings():
            settings = json.loads(os.environ["CHAT_FALLBACK_PROVIDERS"])
            settings.append(dict(settings[0], api_key_env="MISSING_SECOND_BACKUP_KEY"))
            with patch.dict(os.environ, {"CHAT_FALLBACK_PROVIDERS": json.dumps(settings), "MISSING_SECOND_BACKUP_KEY": ""}), patch("openai.OpenAI", return_value=backup):
                self.assertIs(chat_call(primary, "generation", "create", model="primary"), backup.chat.completions.create.return_value)
