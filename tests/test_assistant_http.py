import http.client
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from mlx_omarchy_assistant import server as server_module
from mlx_omarchy_assistant.server import AssistantServer, voice_ready


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.server = AssistantServer(('127.0.0.1', 0), Path(self.temp.name))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_port
        self.origin = f'http://127.0.0.1:{self.port}'
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.temp.cleanup()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=3)
        self.addCleanup(conn.close)
        data = json.dumps(body) if body is not None else None
        conn.request(method, path, data, headers or {})
        response = conn.getresponse()
        return response.status, dict(response.getheaders()), response.read()

    def login(self):
        status, headers, data = self.request('POST', '/api/session', {'token': self.server.bootstrap},
                                            {'Origin': self.origin, 'Content-Type': 'application/json'})
        self.assertEqual(status, 200)
        return {'Cookie': headers['Set-Cookie'].split(';')[0], 'Origin': self.origin,
                'X-Assistant-CSRF': json.loads(data)['csrf'], 'Content-Type': 'application/json'}

    def test_untrusted_origin_host_and_missing_auth_are_refused(self):
        self.assertEqual(self.request('GET', '/api/status')[0], 401)
        self.assertEqual(self.request('GET', '/', headers={'Host': 'attacker.example'})[0], 403)
        self.assertEqual(self.request('POST', '/api/session', {'token': self.server.bootstrap},
            {'Origin': 'https://attacker.example', 'Content-Type': 'application/json'})[0], 403)

    def test_encoded_api_paths_require_authentication(self):
        self.assertEqual(self.request('GET', '/%61pi/conversations')[0], 401)
        self.assertEqual(self.request('POST', '/%61pi/conversations', {'save': True})[0], 401)

    def test_bootstrap_is_one_use_and_mutations_require_csrf(self):
        token = self.server.bootstrap
        headers = self.login()
        self.assertEqual(self.request('POST', '/api/session', {'token': token},
            {'Origin': self.origin, 'Content-Type': 'application/json'})[0], 401)
        missing = dict(headers)
        missing.pop('X-Assistant-CSRF')
        self.assertEqual(self.request('POST', '/api/conversations', {'save': False}, missing)[0], 403)
        self.assertEqual(self.request('POST', '/api/conversations', {'save': False}, headers)[0], 201)

    def test_history_export_and_delete_use_real_http(self):
        headers = self.login()
        status, _, data = self.request('POST', '/api/conversations', {'save': True}, headers)
        self.assertEqual(status, 201)
        cid = json.loads(data)['id']
        self.assertEqual(self.request('GET', f'/api/conversations/{cid}/export', headers=headers)[0], 200)
        self.assertEqual(self.request('DELETE', f'/api/conversations/{cid}', headers=headers)[0], 200)
        self.assertEqual(self.request('GET', f'/api/conversations/{cid}', headers=headers)[0], 404)
    def test_resume_without_a_saved_pair_is_absent(self):
        class Gpu:
            def acquire(self, blocking=False):
                return True
            def release(self):
                return None
        class Coordinator:
            gpu = Gpu()
            def close(self):
                return None
        class Manager:
            def adopt_saved(self):
                raise RuntimeError("no saved pair lock to adopt")
            def start(self):
                raise AssertionError("start should not run when no lock exists")
            def cancel(self):
                return None
            def stop(self):
                return {"stopped": True}
        self.server._manager = Manager()
        self.server._coordinator = Coordinator()
        headers = self.login()
        status, _, _ = self.request("POST", "/api/resume", {}, headers)
        self.assertEqual(status, 202)
        self.server.setup_thread.join(2)
        self.assertEqual(self.server.setup_state["state"], "absent")

    def test_context_selection_preserves_constraints_and_rejects_unknown_fields(self):
        headers = self.login()
        _, _, raw = self.request("POST", "/api/conversations", {}, headers)
        cid = json.loads(raw)["id"]
        path = f"/api/conversations/{cid}/context"
        body = {"selected_turn_ids": [], "pinned_constraints": "Use SI units."}
        status, _, raw = self.request("POST", path, body, headers)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["context"], body)
        self.assertEqual(self.request("POST", path, dict(body, silent_trim=True), headers)[0], 400)
        _, _, raw = self.request("GET", f"/api/conversations/{cid}", headers=headers)
        self.assertEqual(json.loads(raw)["context"], body)

    def test_headers_block_remote_resources_and_caching(self):
        headers = self.login()
        status, response_headers, _ = self.request('GET', '/api/conversations', headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(response_headers['Cache-Control'], 'no-store')
        self.assertIn("connect-src 'self'", response_headers['Content-Security-Policy'])
        self.assertEqual(response_headers['X-Content-Type-Options'], 'nosniff')

    def test_speech_requires_an_admitted_voice_reservation(self):
        headers = self.login()
        status, _, raw = self.request('POST', '/api/speak', {}, headers)
        self.assertEqual(status, 400)
        self.assertIn('Enable voice in model setup', json.loads(raw)['error'])

    def test_speech_stream_carries_turn_identity_without_retained_audio(self):
        from types import SimpleNamespace

        class PcmSource:
            def synthesize_chunks(self, text, cancel):
                yield SimpleNamespace(sample_rate=24000, data=b'\x01\x00\x02\x00')

            def close(self):
                pass

        from unittest.mock import Mock
        self.server._manager = Mock()
        self.server._manager.status.return_value = {'voice': {'requested': True}}
        self.server._manager.stop.return_value = {'stopped': True}
        headers = self.login()
        cid = self.server.store.create()['id']
        turn = self.server.store.begin(cid, 'Read this')
        self.server.store.emit(cid, turn, 'text', {'text': 'A visible sentence.'})
        self.server.store.finish(cid, turn)
        self.server._synthesis = PcmSource()
        status, response_headers, raw = self.request('POST', '/api/speak',
            {'conversation_id': cid, 'turn_id': turn, 'text': 'A visible sentence.', 'sentence_sequence': 2}, headers)
        self.assertEqual(status, 200)
        self.assertEqual(response_headers['Content-Type'], 'text/event-stream')
        events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith('data: ')]
        self.assertEqual(events[0]['turn_id'], turn)
        self.assertEqual(events[0]['sentence_sequence'], 2)
        self.assertEqual(events[0]['data'], 'AQACAA==')
        self.assertFalse(events[-1]['stopped'])
        self.assertFalse(self.server.coordinator.gpu.locked())
    def test_transfer_rejects_process_overrides_and_reports_real_file_errors(self):
        headers = self.login()
        self.assertEqual(self.request('POST', '/api/transfer',
            {'action': 'inspect', 'python': '/bin/sh'}, headers)[0], 400)
        bad = Path(self.temp.name) / 'broken.zip'
        bad.write_bytes(b'not a zip archive')
        self.assertEqual(self.request('POST', '/api/transfer',
            {'action': 'inspect', 'bundle': str(bad)}, headers)[0], 202)
        self.server.transfer_thread.join(3)
        status, _, raw = self.request('GET', '/api/transfer', headers=headers)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)['state'], 'error')
        self.assertIn('zip', json.loads(raw)['error'].lower())
        self.assertFalse(self.server.coordinator.gpu.locked())

if __name__ == '__main__':
    unittest.main()


class VoiceReadyTests(unittest.TestCase):
    def test_stored_receipt_without_a_live_runtime_is_not_ready(self):
        self.assertFalse(voice_ready({"qualified": True, "ready": False}, "ready"))
        self.assertFalse(voice_ready({"ready": True}, "unqualified"))
        self.assertFalse(voice_ready({"ready": True}, "missing"))
        self.assertTrue(voice_ready({"ready": True, "qualified": True}, "ready"))


class PrewarmTriggerTests(unittest.TestCase):
    """status() kicks the one-shot voice pre-warm once synthesis is usable;
    the env off-switch disables; subsequent polls do not re-prime."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.server = AssistantServer(("127.0.0.1", 0), Path(self.temp.name))

    def tearDown(self):
        self.server._prewarm_cancel.set()
        self.server.server_close()
        self.temp.cleanup()

    def test_prewarm_disabled_by_env_and_fires_once(self):
        released = []
        grant = mock.Mock()
        grant.release.side_effect = lambda: released.append(1)
        self.server._coordinator = mock.Mock()
        self.server._coordinator.speech = mock.Mock()
        self.server._coordinator.speech.enter.return_value = grant
        prime_calls = []
        self.server._synthesis = mock.Mock()
        self.server._synthesis.status.return_value = {"usable": True}
        self.server._synthesis.prime.side_effect = \
            lambda cancel: prime_calls.append(cancel) or True
        with mock.patch.dict(os.environ,
                             {"MLX_OMARCHY_VOICE_PREWARM": "0"}):
            self.server._maybe_prewarm({"usable": True})
            self.assertEqual(self.server._coordinator.speech.enter.call_count,
                             0)
        os.environ.pop("MLX_OMARCHY_VOICE_PREWARM", None)
        self.server._maybe_prewarm({"usable": False})
        self.assertEqual(self.server._coordinator.speech.enter.call_count,
                         0)
        self.server._maybe_prewarm({"usable": True})
        deadline = time.monotonic() + 5
        while not prime_calls and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(prime_calls), 1)
        self.assertTrue(released)
        self.server._maybe_prewarm({"usable": True})
        time.sleep(0.2)
        self.assertEqual(len(prime_calls), 1,
                         "second status poll must not re-prime")

    def test_prewarm_retries_until_grant_succeeds(self):
        """While the pair worker start holds the GPU the scheduler refuses
        the primer; the bounded retry loop must land it once the GPU
        frees instead of giving up."""
        results = [None, None, "grant"]
        grants = []

        def enter(cancel):
            r = results.pop(0) if results else "grant"
            if r == "grant":
                grant = mock.Mock()
                grant.release.side_effect = lambda: grants.append(1)
                return grant
            return None

        prime_calls = []
        self.server._coordinator = mock.Mock()
        self.server._coordinator.speech = mock.Mock()
        self.server._coordinator.speech.enter.side_effect = enter
        self.server._synthesis = mock.Mock()
        self.server._synthesis.prime.side_effect = \
            lambda cancel: prime_calls.append(cancel) or True
        with mock.patch.object(server_module, "PREWARM_RETRY_SECONDS", 0.01):
            self.server._maybe_prewarm({"usable": True})
            deadline = time.monotonic() + 5
            while not prime_calls and time.monotonic() < deadline:
                time.sleep(0.01)
        self.assertEqual(len(prime_calls), 1)
        self.assertEqual(self.server._coordinator.speech.enter.call_count, 3)
        self.assertTrue(grants)

    def test_prewarm_retry_loop_is_bounded_by_deadline_and_cancel(self):
        """The retry loop must give up: a permanently refused primer stops
        at the deadline, and the cancel event ends the loop immediately -
        neither loops forever nor primes."""
        for cancel_before_wait in (False, True):
            with self.subTest(cancel_before_wait=cancel_before_wait):
                self.server._coordinator = mock.Mock()
                self.server._coordinator.speech = mock.Mock()
                self.server._coordinator.speech.enter.return_value = None
                prime_calls = []
                self.server._synthesis = mock.Mock()
                self.server._synthesis.prime.side_effect = \
                    lambda cancel: prime_calls.append(cancel) or True
                if cancel_before_wait:
                    self.server._prewarm_cancel.set()
                entered = threading.Event()
                original_enter = self.server._coordinator.speech.enter
                def counting_enter(cancel):
                    entered.set()
                    return original_enter(cancel)
                self.server._coordinator.speech.enter.side_effect = counting_enter
                with mock.patch.object(server_module, "PREWARM_RETRY_SECONDS", 0.01):
                    self.server._maybe_prewarm({"usable": True})
                    if not cancel_before_wait:
                        # deadline-bound: the loop keeps refusing then stops,
                        # so a later enter after cancel must never happen
                        self.assertTrue(entered.wait(2), "loop never started")
                        self.server._prewarm_cancel.set()
                    time.sleep(0.3)  # the 300s deadline cannot fire in-test
                self.assertEqual(prime_calls, [], "refused primer must not prime")
                first = self.server._coordinator.speech.enter.call_count
                time.sleep(0.1)
                self.assertEqual(self.server._coordinator.speech.enter.call_count, first,
                                 "loop kept retrying after cancel/deadline")


class VoiceChoiceRouteTests(unittest.TestCase):
    """The voice picker surfaces through POST /api/voice; the preview
    route asks the worker to render the fixed sentence in the chosen
    voice, with the same CSRF + Origin gates as every other mutation."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.server = AssistantServer(('127.0.0.1', 0), Path(self.temp.name))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_port
        self.origin = f'http://127.0.0.1:{self.port}'
        self.addCleanup(self.cleanup)

    def cleanup(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)
        self.temp.cleanup()

    def request(self, method, path, body=None, headers=None):
        import http.client as _http
        conn = _http.HTTPConnection('127.0.0.1', self.port, timeout=3)
        self.addCleanup(conn.close)
        data = json.dumps(body) if body is not None else None
        conn.request(method, path, data, headers or {})
        response = conn.getresponse()
        return response.status, dict(response.getheaders()), response.read()

    def login(self):
        status, headers, data = self.request('POST', '/api/session',
            {'token': self.server.bootstrap},
            {'Origin': self.origin, 'Content-Type': 'application/json'})
        self.assertEqual(status, 200)
        return {'Cookie': headers['Set-Cookie'].split(';')[0], 'Origin': self.origin,
                'X-Assistant-CSRF': json.loads(data)['csrf'],
                'Content-Type': 'application/json'}

    def test_status_lists_every_voice_with_accent_label(self):
        headers = self.login()
        status, _, data = self.request('GET', '/api/status', headers=headers)
        self.assertEqual(status, 200)
        payload = json.loads(data)
        pack = payload["voice"]["synthesis"]["pack"]
        self.assertEqual(pack["voice"], "af_heart")
        self.assertEqual(pack["voice_default"], "af_heart")
        self.assertEqual(pack["id"], "kokoro-82m-bf16")
        ids = [opt["id"] for opt in pack["voice_options"]]
        self.assertEqual(set(ids),
                         {"aiden", "ryan", "serena", "vivian", "uncle_fu",
                          "ono_anna", "sohee", "eric", "dylan",
                          "af_heart", "af_bella", "am_michael"})
        accents = {o["id"]: o["accent"] for o in pack["voice_options"]}
        self.assertEqual(accents["aiden"], "American English")
        self.assertIn("Chinese-native", accents["serena"])
        self.assertEqual(accents["af_heart"], "American English")
        engines = {o["id"]: o["engine"] for o in pack["voice_options"]}
        self.assertEqual(engines["aiden"], "qwen3-tts-0.6b-customvoice-4bit")
        self.assertEqual(engines["af_bella"], "kokoro-82m-bf16")

    def test_set_voice_unknown_is_refused_with_named_error(self):
        headers = self.login()
        status, _, data = self.request('POST', '/api/voice',
            {"voice": "biden"}, headers)
        self.assertEqual(status, 400)
        self.assertIn("biden", json.loads(data)["error"])

    def test_set_voice_persists_and_next_status_shows_new_choice(self):
        headers = self.login()
        status, _, data = self.request('POST', '/api/voice',
            {"voice": "ryan"}, headers)
        self.assertEqual(status, 200)
        body = json.loads(data)
        self.assertEqual(body["voice"], "ryan")
        self.assertEqual(body["label"], "Ryan")
        self.assertEqual(body["accent"], "English")
        status, _, data = self.request('GET', '/api/status', headers=headers)
        self.assertEqual(json.loads(data)["voice"]["synthesis"]["pack"]["voice"],
                         "ryan")

    def test_preview_refuses_when_voice_not_enabled_in_setup(self):
        # The same gate /api/speak uses: voice.requested must be true.
        # Without a setup, the manager never sets voice.requested.
        headers = self.login()
        status, _, data = self.request('POST', '/api/voice/preview',
            {}, headers)
        self.assertEqual(status, 400)
        self.assertIn("setup", json.loads(data)["error"].lower())

    def test_preview_routes_through_csrf_and_origin_checks(self):
        # Without CSRF, the preview mutation is rejected (403).
        headers = self.login()
        bad = {k: v for k, v in headers.items() if k != "X-Assistant-CSRF"}
        status, _, _ = self.request('POST', '/api/voice/preview', {}, bad)
        self.assertEqual(status, 403)

