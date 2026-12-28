"""Synthetic OpenHands controller observations. No credentials or model calls."""

import unittest

import test_audit
from event_status import ProviderFailure, event_status


class EventStatusTests(unittest.TestCase):
    def test_only_terminal_provider_errors_block_scoring(self):
        for reason in ("APIConnectionError: private", "RateLimitError: private",
                       "AuthenticationError: private", "BadRequestError: private",
                       "STATUS$ERROR_LLM_SERVICE_UNAVAILABLE",
                       "CHAT_INTERFACE$AGENT_RATE_LIMITED_STOPPED_MESSAGE"):
            with self.subTest(reason=reason), self.assertRaises(ProviderFailure) as caught:
                event_status("error", reason)
            self.assertNotIn("private", str(caught.exception))
        with self.assertRaises(ProviderFailure):
            event_status("rate_limited", "")
        self.assertEqual(event_status("finished", "APIError: recovered"), "finished")
        self.assertEqual(event_status("error", "LLMNoActionError: APIError"), "error")
        self.assertEqual(event_status("error", ""), "error")

    def test_explicit_context_and_refusal_reasons(self):
        for reason in ("LLMContextWindowExceedError: ", "ContextWindowExceededError: limit",
                       "BadRequestError: context_length_exceeded", "BadRequestError: max_tokens_exceeded"):
            self.assertEqual(event_status("error", reason), "context_limit")
        for reason in ("ContentPolicyViolationError: refused", "BadRequestError: content_policy_violation",
                       "STATUS$ERROR_LLM_CONTENT_POLICY_VIOLATION", "BadRequestError: content_filter"):
            self.assertEqual(event_status("error", reason), "refusal")

    def harbor_fixture(self):
        fixture = test_audit.AuditTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        return fixture

    @staticmethod
    def set_error(fixture, reason):
        test_audit.save(fixture.agent / "sessions/s1/events/10.json", {
            "source": "environment", "observation": "agent_state_changed",
            "extras": {"agent_state": "error", "reason": reason},
        })

    def test_provider_failure_after_an_earlier_completion(self):
        fixture = self.harbor_fixture()
        self.set_error(fixture, "APIConnectionError: private endpoint")
        with self.assertRaises(ProviderFailure) as caught:
            fixture.check()
        self.assertNotIn("private endpoint", str(caught.exception))

    def test_first_request_has_no_completion_or_harbor_exception(self):
        fixture = self.harbor_fixture()
        (fixture.agent / "completions/openai__test-model-1.2.json").unlink()
        for reason in ("LLMContextWindowExceedError: ", "ContentPolicyViolationError: refused"):
            self.set_error(fixture, reason)
            self.assertEqual(fixture.check(), 1)
        self.set_error(fixture, "LLMNoActionError: no evidence of a request")
        with self.assertRaises(ValueError):
            fixture.check()


if __name__ == "__main__":
    unittest.main()
