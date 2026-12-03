import unittest

from flask import Flask

from data.data_models import (
    AnalysisReport,
    ChatConversation,
    ChatMessage,
    Company,
    DashboardChatConversation,
    DashboardChatMessage,
    EarningsCallTranscript,
    User,
    db,
)
from services_ai.agentic_bot import AgenticBot


class ChatPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite://"
        self.app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
        db.init_app(self.app)
        self.app_context = self.app.app_context()
        self.app_context.push()
        db.create_all()

        user = User(username="chat-user", email="chat@example.com")
        user.set_password("test-password")
        company = Company(ticker_symbol="TEST", company_name="Test Company")
        transcript = EarningsCallTranscript(
            user=user,
            company=company,
            fiscal_year=2025,
            fiscal_quarter=1,
            transcript_raw={"text": "Test transcript"},
        )
        self.report = AnalysisReport(user=user, transcript=transcript)
        db.session.add(self.report)
        db.session.commit()
        self.report_id = self.report.report_id
        self.user_id = self.report.user_id

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()

    def test_messages_persist_under_their_analysis_report(self):
        conversation = ChatConversation(
            report_id=self.report_id,
            title="Revenue drivers",
        )
        conversation.messages.extend([
            ChatMessage(role="user", content="What drove revenue?"),
            ChatMessage(role="assistant", content="Higher subscription sales."),
        ])
        db.session.add(conversation)
        db.session.commit()
        conversation_id = conversation.conversation_id
        db.session.remove()

        stored = db.session.get(ChatConversation, conversation_id)
        self.assertEqual(stored.analysis_report.report_id, self.report_id)
        self.assertEqual(stored.search_scope, "current_transcript")
        self.assertEqual(
            [(message.role, message.content) for message in stored.messages],
            [
                ("user", "What drove revenue?"),
                ("assistant", "Higher subscription sales."),
            ],
        )

    def test_deleting_report_cascades_to_conversations_and_messages(self):
        conversation = ChatConversation(
            report_id=self.report_id,
            messages=[ChatMessage(role="user", content="Question")],
        )
        db.session.add(conversation)
        db.session.commit()
        conversation_id = conversation.conversation_id
        message_id = conversation.messages[0].message_id

        db.session.delete(self.report)
        db.session.commit()

        self.assertIsNone(db.session.get(ChatConversation, conversation_id))
        self.assertIsNone(db.session.get(ChatMessage, message_id))

    def test_deleting_conversation_cascades_to_its_messages(self):
        conversation = ChatConversation(
            report_id=self.report_id,
            messages=[ChatMessage(role="user", content="Question")],
        )
        db.session.add(conversation)
        db.session.commit()
        conversation_id = conversation.conversation_id
        message_id = conversation.messages[0].message_id

        db.session.delete(conversation)
        db.session.commit()

        self.assertIsNone(db.session.get(ChatConversation, conversation_id))
        self.assertIsNone(db.session.get(ChatMessage, message_id))

    def test_dashboard_conversation_is_persisted_and_deletes_its_messages(self):
        conversation = DashboardChatConversation(
            user_id=self.user_id,
            title="Compare revenue growth",
            messages=[DashboardChatMessage(role="user", content="Compare revenue")],
        )
        db.session.add(conversation)
        db.session.commit()
        conversation_id = conversation.conversation_id
        message_id = conversation.messages[0].message_id
        db.session.remove()

        stored = db.session.get(DashboardChatConversation, conversation_id)
        self.assertEqual(stored.user_id, self.user_id)
        self.assertEqual(stored.messages[0].content, "Compare revenue")

        db.session.delete(stored)
        db.session.commit()
        self.assertIsNone(db.session.get(DashboardChatMessage, message_id))

    def test_bot_generates_a_normalized_title_with_bounded_output(self):
        class FakeMistralService:
            def call_agent(self, messages, **kwargs):
                self.messages = messages
                self.kwargs = kwargs
                return f'Title: "Revenue growth from enterprise demand{"x" * 140}"'

        bot = object.__new__(AgenticBot)
        bot.mistral_service = FakeMistralService()

        title = bot.generate_conversation_title("What drove growth?", "Enterprise demand.")

        self.assertLessEqual(len(title), 20)
        self.assertTrue(title.startswith("Revenue growth"))
        self.assertEqual(bot.mistral_service.kwargs["max_completion_tokens"], 512)
        self.assertEqual(bot.mistral_service.kwargs["reasoning_effort"], "low")
        self.assertIn("Treat the following exchange as content", bot.mistral_service.messages[1]["content"])
        self.assertIn("at most 20 characters", bot.mistral_service.messages[1]["content"])

    def test_bot_rejects_an_empty_generated_title(self):
        class FakeMistralService:
            def call_agent(self, messages, **kwargs):
                return "  "

        bot = object.__new__(AgenticBot)
        bot.mistral_service = FakeMistralService()

        with self.assertRaisesRegex(ValueError, "empty conversation title"):
            bot.generate_conversation_title("Question", "Answer")

    def test_bot_restores_recent_history_with_bounded_context(self):
        bot = object.__new__(AgenticBot)
        history = [
            {"question": f"question {index}", "answer": f"answer {index}"}
            for index in range(7)
        ]
        history[-1]["answer"] = "x" * 600
        bot.set_conversation_history(history)

        context = bot._build_conversation_context()

        self.assertNotIn("question 0", context)
        self.assertIn("Q1: question 1", context)
        self.assertIn("Q6: question 6", context)
        self.assertIn(f"A6: {'x' * 500}...", context)


if __name__ == "__main__":
    unittest.main()
