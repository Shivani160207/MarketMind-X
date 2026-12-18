
import unittest

from conversation_memory import (
    ConversationMemory,
    ConversationTurn,
)

from concurrent.futures import ThreadPoolExecutor

class TestConversationMemory(unittest.TestCase):

    def setUp(self):
        self.memory = ConversationMemory()

    def test_new_session_has_empty_context(self):
        context = self.memory.get_context("session_1")

        self.assertEqual(context.history, ())
        self.assertEqual(dict(context.active_entities), {})

    def test_records_conversation_turn(self):
        context = self.memory.record_turn(
            "session_1",
            "Explain case_36",
            "Case 36 has a confirmed allocation.",
        )

        self.assertEqual(len(context.history), 1)
        self.assertIsInstance(context.history[0], ConversationTurn)
        self.assertEqual(
            context.history[0].user_message,
            "Explain case_36",
        )

    def test_history_is_bounded(self):
        memory = ConversationMemory(max_turns=2)

        for number in range(3):
            memory.record_turn(
                "session_1",
                f"Question {number}",
                f"Answer {number}",
            )

        context = memory.get_context("session_1")

        self.assertEqual(len(context.history), 2)
        self.assertEqual(
            context.history[0].user_message,
            "Question 1",
        )

    def test_sessions_are_isolated(self):
        self.memory.record_turn(
            "session_1",
            "Explain case_36",
            "Answer one",
            {"case_id": "case_36"},
        )

        context = self.memory.get_context("session_2")

        self.assertEqual(context.history, ())
        self.assertEqual(dict(context.active_entities), {})

    def test_explicit_entities_are_recorded(self):
        context = self.memory.record_turn(
            "session_1",
            "Compare campaign_10 and campaign_20",
            "Comparison completed.",
            {
                "campaign_id": [
                    "campaign_10",
                    "campaign_20",
                ]
            },
        )

        self.assertEqual(
            context.active_entities["campaign_id"],
            ("campaign_10", "campaign_20"),
        )

    def test_distinct_cases_are_preserved(self):
        self.memory.record_turn(
            "session_1",
            "Explain case_36",
            "Answer one",
            {"case_id": "case_36"},
        )

        context = self.memory.record_turn(
            "session_1",
            "Now explain case_42",
            "Answer two",
            {"case_id": "case_42"},
        )

        self.assertEqual(
            context.active_entities["case_id"],
            ("case_36", "case_42"),
        )

    def test_repeated_entity_moves_to_recent_position(self):
        self.memory.record_turn(
            "session_1",
            "Explain case_36",
            "Answer one",
            {"case_id": "case_36"},
        )

        context = self.memory.record_turn(
            "session_1",
            "Explain case_42",
            "Answer two",
            {"case_id": "case_42"},
        )

        context = self.memory.record_turn(
            "session_1",
            "Return to case_36",
            "Answer three",
            {"case_id": "case_36"},
        )

        self.assertEqual(
            context.active_entities["case_id"],
            ("case_42", "case_36"),
        )

    def test_entity_history_is_bounded(self):
        memory = ConversationMemory(max_entities_per_type=2)

        for case_id in ("case_1", "case_2", "case_3"):
            memory.record_turn(
                "session_1",
                f"Explain {case_id}",
                "Answer",
                {"case_id": case_id},
            )

        context = memory.get_context("session_1")

        self.assertEqual(
            context.active_entities["case_id"],
            ("case_2", "case_3"),
        )

    def test_reset_session(self):
        self.memory.record_turn(
            "session_1",
            "Explain case_36",
            "Answer",
            {"case_id": "case_36"},
        )

        self.assertTrue(self.memory.reset_session("session_1"))

        context = self.memory.get_context("session_1")

        self.assertEqual(context.history, ())
        self.assertEqual(dict(context.active_entities), {})

    def test_reset_unknown_session(self):
        self.assertFalse(self.memory.reset_session("unknown"))

    def test_session_limit(self):
        memory = ConversationMemory(max_sessions=2)

        memory.get_context("session_1")
        memory.get_context("session_2")
        memory.get_context("session_3")

        self.assertEqual(memory.session_count(), 2)

        # The oldest session must have been evicted.
        # Re-accessing it creates a new, empty session.
        context = memory.get_context("session_1")

        self.assertEqual(context.history, ())
        self.assertEqual(memory.session_count(), 2)

    def test_rejects_unknown_entity_type(self):
        with self.assertRaises(ValueError):
            self.memory.record_turn(
                "session_1",
                "Question",
                "Answer",
                {"student_id": "student_1"},
            )

    def test_rejects_invalid_entity_value(self):
        with self.assertRaises(ValueError):
            self.memory.record_turn(
                "session_1",
                "Question",
                "Answer",
                {"case_id": "case 36; DROP TABLE"},
            )

    def test_rejects_empty_messages(self):
        with self.assertRaises(ValueError):
            self.memory.record_turn(
                "session_1",
                "",
                "Answer",
            )

    def test_clear_all(self):
        self.memory.get_context("session_1")
        self.memory.get_context("session_2")

        self.memory.clear_all()

        self.assertEqual(self.memory.session_count(), 0)
    
    def test_eviction_uses_least_recently_used_session(self):
        memory = ConversationMemory(max_sessions=2)

        memory.record_turn("session_1", "Q1", "A1")
        memory.record_turn("session_2", "Q2", "A2")

        # Touch session_1, making session_2 the least recently used.
        memory.get_context("session_1")

        memory.record_turn("session_3", "Q3", "A3")

        self.assertEqual(memory.session_count(), 2)

        # session_1 must still retain its history.
        self.assertEqual(
            len(memory.get_context("session_1").history),
            1,
        )

        # session_2 was evicted; accessing it creates a fresh session.
        self.assertEqual(
            memory.get_context("session_2").history,
            (),
        )

    def test_returned_snapshot_cannot_mutate_internal_entities(self):
        self.memory.record_turn(
            "session_1",
            "Explain case_36",
            "Answer",
            {"case_id": "case_36"},
        )

        snapshot = self.memory.get_context("session_1")
        snapshot.active_entities["case_id"] = ("case_999",)

        fresh = self.memory.get_context("session_1")

        self.assertEqual(
            fresh.active_entities["case_id"],
            ("case_36",),
        )

    def test_set_entities_are_deterministic(self):
        context = self.memory.record_turn(
            "session_1",
            "Compare campaigns",
            "Done",
            {"campaign_id": {"campaign_20", "campaign_10"}},
        )

        self.assertEqual(
            context.active_entities["campaign_id"],
            ("campaign_10", "campaign_20"),
        )

    def test_invalid_session_id_is_rejected(self):
        for session_id in ("", "   ", None):
            with self.subTest(session_id=session_id):
                with self.assertRaises(ValueError):
                    self.memory.get_context(session_id)

    def test_session_id_length_is_bounded(self):
        with self.assertRaises(ValueError):
            self.memory.get_context("s" * 129)

    def test_concurrent_sessions_remain_isolated(self):
        def write_session(number):
            session_id = f"session_{number}"
            self.memory.record_turn(
                session_id,
                f"Question {number}",
                f"Answer {number}",
                {"case_id": f"case_{number}"},
            )
            return self.memory.get_context(session_id)

        with ThreadPoolExecutor(max_workers=8) as executor:
            contexts = list(executor.map(write_session, range(1, 21)))

        self.assertEqual(len(contexts), 20)

        for number, context in enumerate(contexts, start=1):
            self.assertEqual(
                context.active_entities["case_id"],
                (f"case_{number}",),
            )


if __name__ == "__main__":
    unittest.main()
