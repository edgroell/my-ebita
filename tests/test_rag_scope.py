import unittest
from types import SimpleNamespace

from services_ai.agentic_bot import AgenticBot
from services_ai.rag_manager import RAGManager


class FakeVectorStore:
    def __init__(self):
        self.filters = []
        self.documents = [
            SimpleNamespace(
                page_content="Revenue grew.",
                metadata={
                    "transcript_id": 12,
                    "ticker_symbol": "TEST",
                    "fiscal_year": 2025,
                    "fiscal_quarter": 2,
                },
            )
        ]

    def similarity_search(self, query, k, filter):
        self.filters.append(filter)
        return self.documents


class RagScopeTests(unittest.TestCase):
    def setUp(self):
        self.vector_store = FakeVectorStore()
        self.rag = RAGManager(self.vector_store)

    def test_multi_transcript_retrieval_uses_an_in_filter(self):
        self.rag.retrieve_context("revenue", transcript_ids=[12, 18])

        self.assertEqual(
            self.vector_store.filters,
            [{"transcript_id": {"$in": [12, 18]}}],
        )

    def test_retrieval_requires_an_explicit_scope(self):
        with self.assertRaisesRegex(ValueError, "transcript scope is required"):
            self.rag.retrieve_context("revenue")

    def test_agent_cannot_broaden_a_current_report_only_scope(self):
        bot = self._make_bot(search_scope="current_transcript")

        result = bot._rag_search_impl("compare results", "my_transcripts")

        self.assertIn("Cross-transcript search is not enabled", result)
        self.assertEqual(self.vector_store.filters, [])

    def test_current_scope_stays_on_the_report_transcript(self):
        bot = self._make_bot(search_scope="my_transcripts")

        bot._rag_search_impl("revenue", "current_transcript")

        self.assertEqual(
            self.vector_store.filters,
            [{"transcript_id": 12}],
        )

    def test_agent_broad_search_is_limited_to_authorized_transcripts(self):
        bot = self._make_bot(search_scope="my_transcripts")

        result = bot._rag_search_impl("compare results", "my_transcripts")

        self.assertEqual(
            self.vector_store.filters,
            [{"transcript_id": {"$in": [12, 18]}}],
        )
        self.assertIn("[Source: TEST | Q2 2025 | transcript 12]", result)

    def test_dashboard_search_always_uses_all_authorized_transcripts(self):
        bot = self._make_bot(search_scope="my_transcripts")
        bot.transcript_id = None
        bot.always_search_all_transcripts = True

        bot._rag_search_impl("revenue", "current_transcript")

        self.assertEqual(
            self.vector_store.filters,
            [{"transcript_id": {"$in": [12, 18]}}],
        )

    def _make_bot(self, search_scope):
        bot = object.__new__(AgenticBot)
        bot._tool_calls_this_query = {}
        bot._lf = None
        bot._staan_api_key = None
        bot.transcript_id = 12
        bot.search_scope = search_scope
        bot.always_search_all_transcripts = False
        bot.allowed_transcript_ids = [12, 18]
        bot.rag = self.rag
        return bot


if __name__ == "__main__":
    unittest.main()
