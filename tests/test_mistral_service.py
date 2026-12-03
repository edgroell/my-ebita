import unittest
from types import SimpleNamespace

from services_api.mistral_service import MistralService


class MistralServiceTests(unittest.TestCase):
    def test_call_agent_forwards_reasoning_effort_when_specified(self):
        class FakeChat:
            def complete(self, **kwargs):
                self.kwargs = kwargs
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content="Quarterly revenue growth")
                        )
                    ]
                )

        fake_chat = FakeChat()
        service = object.__new__(MistralService)
        service.client = SimpleNamespace(chat=fake_chat)
        service.model_name = "test-model"

        result = service.call_agent(
            [{"role": "user", "content": "Suggest a title"}],
            max_completion_tokens=96,
            reasoning_effort="low",
        )

        self.assertEqual(result, "Quarterly revenue growth")
        self.assertEqual(fake_chat.kwargs["reasoning_effort"], "low")
        self.assertEqual(fake_chat.kwargs["max_tokens"], 96)

    def test_call_agent_includes_finish_reason_when_response_has_no_text(self):
        class FakeChat:
            def complete(self, **kwargs):
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=None),
                            finish_reason="length",
                        )
                    ]
                )

        service = object.__new__(MistralService)
        service.client = SimpleNamespace(chat=FakeChat())
        service.model_name = "test-model"

        with self.assertRaisesRegex(
            ValueError,
            r"empty or non-text response \(finish_reason=length, content_type=NoneType\)",
        ):
            service.call_agent([{"role": "user", "content": "Suggest a title"}])


if __name__ == "__main__":
    unittest.main()
