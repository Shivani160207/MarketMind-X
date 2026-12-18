
import unittest

from conversation_context_resolver import (
    ConversationContextResolver,
)


class TestConversationContextResolver(unittest.TestCase):

    def setUp(self):
        self.resolver = ConversationContextResolver()

    def test_explicit_case_identifier(self):
        result = self.resolver.resolve(
            "Explain case 36",
            {"case_id": ("case_42",)},
        )

        self.assertEqual(
            result.resolved_entities,
            {"case_id": "case_36"},
        )
        self.assertFalse(result.clarification_required)
        self.assertEqual(result.reason, "explicit_case_identifier")

    def test_case_identifier_with_leading_zeroes(self):
        result = self.resolver.resolve("Explain case 036")

        self.assertEqual(
            result.resolved_entities,
            {"case_id": "case_36"},
        )

    def test_single_active_case_followup(self):
        result = self.resolver.resolve(
            "What about its budget?",
            {"case_id": ("case_36",)},
        )

        self.assertEqual(
            result.resolved_entities,
            {"case_id": "case_36"},
        )
        self.assertFalse(result.clarification_required)

    def test_that_case_followup(self):
        result = self.resolver.resolve(
            "Tell me more about that case",
            {"case_id": ("case_36",)},
        )

        self.assertEqual(
            result.resolved_entities,
            {"case_id": "case_36"},
        )

    def test_multiple_active_cases_require_clarification(self):
        result = self.resolver.resolve(
            "What about its budget?",
            {"case_id": ("case_36", "case_42")},
        )

        self.assertTrue(result.clarification_required)
        self.assertEqual(
            result.reason,
            "ambiguous_active_cases",
        )
        self.assertEqual(dict(result.resolved_entities), {})

    def test_no_active_case_requires_clarification(self):
        result = self.resolver.resolve("What about its budget?")

        self.assertTrue(result.clarification_required)
        self.assertEqual(
            result.reason,
            "missing_case_context",
        )

    def test_unrelated_question_does_not_reuse_case(self):
        result = self.resolver.resolve(
            "Explain the technology stack",
            {"case_id": ("case_36",)},
        )

        self.assertFalse(result.clarification_required)
        self.assertEqual(dict(result.resolved_entities), {})
        self.assertEqual(
            result.reason,
            "no_case_reference_detected",
        )

    def test_multiple_explicit_cases_require_clarification(self):
        result = self.resolver.resolve(
            "Explain case 36 and case 42"
        )

        self.assertTrue(result.clarification_required)
        self.assertEqual(
            result.reason,
            "multiple_explicit_cases",
        )

    def test_explicit_case_overrides_ambiguous_history(self):
        result = self.resolver.resolve(
            "Explain case 42",
            {"case_id": ("case_36", "case_51")},
        )

        self.assertEqual(
            result.resolved_entities,
            {"case_id": "case_42"},
        )
        self.assertFalse(result.clarification_required)

    def test_session_without_case_context(self):
        result = self.resolver.resolve(
            "What about this case?",
            {},
        )

        self.assertTrue(result.clarification_required)

    def test_invalid_question(self):
        with self.assertRaises(ValueError):
            self.resolver.resolve("")

    def test_invalid_active_entities(self):
        with self.assertRaises(TypeError):
            self.resolver.resolve(
                "What about its budget?",
                [],
            )

    def test_comparison_question_with_explicit_case(self):
        result = self.resolver.resolve(
            "Compare case 36 with the previous case",
            {"case_id": ("case_42",)},
        )

        self.assertEqual(
            result.resolved_entities,
            {"case_id": "case_36"},
        )

    def test_context_result_serialization(self):
        result = self.resolver.resolve(
            "What about its budget?",
            {"case_id": ("case_36",)},
        )

        serialized = result.as_dict()

        self.assertEqual(
            serialized["resolved_entities"],
            {"case_id": "case_36"},
        )
        self.assertFalse(serialized["clarification_required"])
    def test_generic_this_campaign_does_not_reuse_case(self):
        result = self.resolver.resolve(
            "Explain this campaign",
            {"case_id": ("case_36",)},
        )

        self.assertFalse(result.clarification_required)
        self.assertEqual(dict(result.resolved_entities), {})
        self.assertEqual(
            result.reason,
            "no_case_reference_detected",
        )

    def test_generic_that_ad_does_not_reuse_case(self):
        result = self.resolver.resolve(
            "What is that advertisement about?",
            {"case_id": ("case_36",)},
        )

        self.assertFalse(result.clarification_required)
        self.assertEqual(dict(result.resolved_entities), {})

    def test_this_case_still_resolves_context(self):
        result = self.resolver.resolve(
            "What about this case?",
            {"case_id": ("case_36",)},
        )

        self.assertEqual(
            result.resolved_entities,
            {"case_id": "case_36"},
        )

    def test_multiple_explicit_cases_are_deduplicated(self):
        result = self.resolver.resolve(
            "Compare case 36 with case 036",
        )

        self.assertFalse(result.clarification_required)
        self.assertEqual(
            result.resolved_entities,
            {"case_id": "case_36"},
        )

    def test_malformed_active_case_is_ignored(self):
        result = self.resolver.resolve(
            "What about its budget?",
            {"case_id": ("not-a-case",)},
        )

        self.assertTrue(result.clarification_required)
        self.assertEqual(
            result.reason,
            "missing_case_context",
        )


if __name__ == "__main__":
    unittest.main()
