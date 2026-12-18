from __future__ import annotations

from pathlib import Path
import sys
import unittest

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))

from analytics import analyze_objective, analyze_performance  # noqa: E402
from data_foundation import (  # noqa: E402
    CampaignBriefLoader, DatabaseManager, EvidenceRecord, EvidenceRepository, load_requests,
)
from optimizer import BudgetOptimizer  # noqa: E402
from request_understanding import candidate_constraint_reasons, constraint_matches, understand_request  # noqa: E402


def scope(region="California", *, audience="adult open-ear earbud shoppers", platform="Instagram", channel="instagram_feed"):
    return EvidenceRecord("case_scopes", "scope_x", {
        "scope_id": "scope_x", "case_id": "case_x", "eligible": 1,
        "country": "US", "region": region, "audience": audience,
        "platform": platform, "channel": channel, "language": "en-US",
        "device": "mobile", "os": "iOS", "age_band": "18+", "max_spend_usd": 100,
    })


def ad(copy="Football-season first-app-session explainer", cta="Learn More"):
    return EvidenceRecord("ads", "ad_x", {
        "ad_id": "ad_x", "campaign_id": "campaign_x", "ad_source": "campaign",
        "ad_copy": copy, "cta": cta,
    })


def request(**updates):
    result = {
        "case_id": "case_x", "campaign_id": "campaign_x",
        "question": "Which ad should receive the next $100?",
        "as_of": "2026-06-10", "decision_deadline": "2026-06-13",
        "budget_usd": 100.0, "objective": "cost_per_outcome",
        "success_event": "qualified_order", "outcome_value_usd": None,
        "incentive_cost_usd": None, "secondary_metric": "quality_rate",
        "secondary_operator": "<=", "secondary_limit_pct": 10,
    }
    result.update(updates)
    return result


class EconomicExtractionTests(unittest.TestCase):
    def test_explicit_signed_ad_values_keep_units_effective_dates_and_provenance(self):
        req = request(
            objective="net_value",
            question=("Use signed contribution terms published and effective on 2026-06-08: "
                      "$22 per qualifying unit for ad_1 and $25 per qualifying unit for ad_2. "
                      "These amounts already reflect returns and offer credits."),
            as_of="2026-06-10",
        )
        context = understand_request(req, "Primary metric: net contribution.")
        one = context.economic_terms("ad_1")
        two = context.economic_terms("ad_2")
        self.assertEqual((one.outcome_value_usd, two.outcome_value_usd), (22, 25))
        self.assertEqual(one.semantic_type, "contribution_margin")
        self.assertTrue(one.incentive_included_in_value)
        self.assertTrue(one.status == "explicit" and one.facts[0].effective_from == "2026-06-08")
        fact = next(item for item in context.facts if item.fact_type == "outcome_value")
        self.assertEqual((fact.source_type, fact.source_id), ("marketing_requests", "case_x"))
        self.assertIn("signed contribution terms", fact.excerpt)
        self.assertTrue(fact.usable_as_of)

    def test_future_effective_signed_value_is_not_usable_at_cutoff(self):
        req = request(
            objective="net_value",
            question=("Signed contribution terms published and effective on 2026-06-11 are "
                      "$22 per qualifying unit for ad_1. These amounts already reflect offer credits."),
        )
        terms = understand_request(req, "Primary metric: net contribution.").economic_terms("ad_1")
        self.assertIsNone(terms.outcome_value_usd)
        self.assertEqual(terms.status, "unavailable")

    def test_revenue_and_gross_value_never_become_contribution(self):
        req = request(
            objective="net_value", outcome_value_usd=90,
            incentive_cost_usd=5,
            question="The product generates $90 gross revenue per order.",
        )
        terms = understand_request(req, "") .economic_terms("ad_x")
        self.assertEqual(terms.semantic_type, "revenue_or_gross_value")
        self.assertEqual(terms.status, "ambiguous")
        self.assertEqual(terms.outcome_value_usd, 90)

    def test_explicit_revenue_in_request_is_not_overridden_by_brief_margin_language(self):
        req = request(
            objective="net_value", outcome_value_usd=90, incentive_cost_usd=5,
            question="The product generates $90 gross revenue per order.",
        )
        terms = understand_request(req, "Primary metric: net contribution.").economic_terms("ad_x")
        self.assertEqual(terms.semantic_type, "revenue_or_gross_value")
        self.assertEqual(terms.status, "ambiguous")
        self.assertEqual(terms.outcome_value_usd, 90)

    def test_blank_incentive_is_unknown_and_blocks_net_value(self):
        req = request(objective="net_value", outcome_value_usd=42, incentive_cost_usd=None,
                      question="Net contribution per retained order is the objective.")
        terms = understand_request(req, "") .economic_terms("ad_x")
        self.assertFalse(terms.incentive_known)
        self.assertEqual(terms.status, "unavailable")
        performance = analyze_performance([], [], success_event="qualified_order", as_of=req["as_of"])
        metric = analyze_objective(
            performance, objective="net_value", outcome_value_usd=42,
            semantic_type="contribution_margin", incentive_known=False,
        ).metric
        self.assertIsNone(metric.value)
        self.assertIn("incentive cost is missing", metric.inputs["reason"])

    def test_structured_fields_precede_conflicting_text_and_are_traceable(self):
        req = request(
            objective="cost_per_outcome", budget_usd=100,
            outcome_value_usd=30, incentive_cost_usd=2,
            question=("Net contribution from orders matters. Use one more $125 block and "
                      "signed contribution terms published and effective on 2026-06-08: "
                      "$22 per qualifying order for ad_1. These amounts already include incentives."),
        )
        context = understand_request(req, "The primary metric is net contribution.")
        self.assertEqual(context.economic_terms("ad_1").outcome_value_usd, 30)
        self.assertEqual(context.economic_terms("ad_1").incentive_cost_usd, 2)
        self.assertGreaterEqual(len(context.conflicts), 2)
        refs = context.evidence_records()
        self.assertTrue(any(row.source_table == "marketing_requests" and row.source_id == "case_x" for row in refs))

    def test_vague_signed_terms_do_not_create_a_numeric_value(self):
        req = request(objective="net_value", question="Use the signed contribution terms for each ad.")
        context = understand_request(req, "Primary metric: net contribution.")
        self.assertIsNone(context.economic_terms("ad_x").outcome_value_usd)
        self.assertEqual(context.economic_terms("ad_x").status, "ambiguous")

    def test_explicit_structured_incentive_is_extracted(self):
        req = request(objective="net_value", outcome_value_usd=42, incentive_cost_usd=0.55,
                      question="Net contribution after incentives is the goal.")
        terms = understand_request(req, "") .economic_terms("ad_x")
        self.assertTrue(terms.incentive_known)
        self.assertEqual(terms.incentive_cost_usd, 0.55)

    def test_effective_ad_limit_can_supply_signed_contribution_and_full_block_price(self):
        req = request(objective="net_value", incentive_cost_usd=0.55)
        limit = EvidenceRecord("ad_limits", "limit_signed", {
            "limit_id": "limit_signed", "scope_id": "scope_x", "ad_id": "ad_x",
            "max_spend_usd": 135, "effective_on": "2026-06-09", "reported_on": "2026-06-09",
            "reason": ("Signed account finance terms for this full $135 booking. Contribution is $9.20 per qualifying order, "
                       "after merchandise and fulfillment costs and before the per-order incentive. Use these terms for this reservation only."),
        })
        context = understand_request(req, "", scopes=[scope()], ads=[ad()], ad_limits=[limit])
        terms = context.economic_terms("ad_x", "scope_x")
        self.assertEqual(terms.outcome_value_usd, 9.2)
        self.assertEqual(terms.incentive_cost_usd, 0.55)
        self.assertEqual(terms.status, "explicit")
        self.assertEqual(context.reservation_price("ad_x", "scope_x"), 135)
        source_fact = next(f for f in context.facts if f.source_type == "ad_limits" and f.fact_type == "outcome_value")
        self.assertEqual(source_fact.source_id, "limit_signed")
        self.assertEqual(source_fact.effective_from, "2026-06-09")

    def test_signed_ad_limit_value_without_incentive_remains_unavailable(self):
        req = request(objective="net_value", incentive_cost_usd=None)
        limit = EvidenceRecord("ad_limits", "limit_missing_incentive", {
            "limit_id": "limit_missing_incentive", "scope_id": "scope_x", "ad_id": "ad_x",
            "max_spend_usd": 135, "effective_on": "2026-06-09", "reported_on": "2026-06-09",
            "reason": "Signed account finance terms for this full $135 booking. Contribution is $9.20 per qualifying order, after merchandise and fulfillment costs and before the per-order incentive.",
        })
        terms = understand_request(req, "", scopes=[scope()], ads=[ad()], ad_limits=[limit]).economic_terms("ad_x", "scope_x")
        self.assertEqual(terms.outcome_value_usd, 9.2)
        self.assertEqual(terms.status, "unavailable")
        self.assertFalse(terms.incentive_known)

    def test_future_ad_limit_is_not_used_for_economic_value_or_reservation(self):
        req = request(objective="net_value", incentive_cost_usd=0.55)
        limit = EvidenceRecord("ad_limits", "future_limit", {
            "limit_id": "future_limit", "scope_id": "scope_x", "ad_id": "ad_x",
            "max_spend_usd": 135, "effective_on": "2026-06-11", "reported_on": "2026-06-11",
            "reason": "Signed account finance terms for this full $135 booking. Contribution is $9.20 per qualifying order, after merchandise and fulfillment costs and before the per-order incentive.",
        })
        context = understand_request(req, "", scopes=[scope()], ads=[ad()], ad_limits=[limit])
        self.assertIsNone(context.economic_terms("ad_x", "scope_x").outcome_value_usd)
        self.assertIsNone(context.reservation_price("ad_x", "scope_x"))


class ConstraintExtractionTests(unittest.TestCase):
    def test_geographic_requirement_is_verified_against_actual_scope(self):
        req = request(question="The client requires one California placement.")
        context = understand_request(req, "", scopes=[scope("California"), scope("New York")])
        geo = next(item for item in context.hard_constraints if item.attribute == "geography")
        self.assertTrue(constraint_matches(geo, scope=scope("California").data, ad=ad().data))
        self.assertFalse(constraint_matches(geo, scope=scope("New York").data, ad=ad().data))
        reasons = candidate_constraint_reasons(context, scope=scope("New York").data,
                                               ad=ad().data, qualifying_outcomes=1)
        self.assertIn("request_constraint_unverified_or_violated:geography", reasons)

    def test_campaign_brief_geography_is_an_enforced_scope_constraint(self):
        req = request()
        scopes = [scope("New York City"), scope("Chicago"), scope("California")]
        context = understand_request(req, "Target adults in New York City and Chicago.", scopes=scopes)
        geo = next(item for item in context.hard_constraints if item.attribute == "geography")
        self.assertTrue(constraint_matches(geo, scope=scopes[0].data, ad=ad().data))
        self.assertTrue(constraint_matches(geo, scope=scopes[1].data, ad=ad().data))
        self.assertFalse(constraint_matches(geo, scope=scopes[2].data, ad=ad().data))

    def test_creative_requirement_only_passes_when_ad_copy_or_cta_verifies_it(self):
        req = request(question="Placement approval requires the shipped creative to use football-season first-app-session explainer.")
        context = understand_request(req, "", scopes=[scope()])
        constraint = next(item for item in context.hard_constraints if item.attribute == "creative")
        self.assertTrue(constraint_matches(constraint, scope=scope().data, ad=ad().data))
        self.assertFalse(constraint_matches(constraint, scope=scope().data, ad=ad("Generic brand copy").data))
        metadata_supported = ad(copy="See what the first session looks like.")
        metadata_supported = EvidenceRecord("ads", "ad_supported", {
            **dict(metadata_supported.data), "media_path": "media/football-season-app.jpg",
        })
        self.assertTrue(constraint_matches(constraint, scope=scope().data, ad=metadata_supported.data))
        metadata_mismatch = EvidenceRecord("ads", "ad_mismatch", {
            **dict(metadata_supported.data), "media_path": "media/battle-royale-app.jpg",
        })
        self.assertFalse(constraint_matches(constraint, scope=scope().data, ad=metadata_mismatch.data))
        self.assertFalse(constraint_matches(constraint, scope=scope().data, ad=ad(copy=None).data))

    def test_channel_requirement_is_hard_but_preference_remains_soft(self):
        hard = understand_request(request(question="The plan must use Instagram."), "", scopes=[scope()])
        preference = understand_request(request(question="The client prefers Instagram."), "", scopes=[scope()])
        self.assertTrue(any(item.attribute == "platform" and item.strength == "hard" for item in hard.constraints))
        self.assertTrue(any(item.attribute == "platform" and item.strength == "preference" for item in preference.constraints))

    def test_explicit_audience_and_channel_prohibitions_are_enforced(self):
        req = request(question="Only adult open-ear earbud shoppers; do not use Instagram.")
        eligible_scope = scope(platform="Facebook", channel="facebook_feed")
        context = understand_request(req, "", scopes=[eligible_scope])
        audience = next(item for item in context.hard_constraints if item.attribute == "audience")
        channel = next(item for item in context.hard_constraints if item.attribute == "platform")
        self.assertEqual(channel.operator, "excludes")
        self.assertTrue(constraint_matches(audience, scope=eligible_scope.data, ad=ad().data))
        self.assertTrue(constraint_matches(channel, scope=eligible_scope.data, ad=ad().data))
        blocked = scope(platform="Instagram", channel="instagram_feed")
        self.assertFalse(constraint_matches(channel, scope=blocked.data, ad=ad().data))

    def test_deadlines_budget_limits_and_minimum_evidence_are_extracted(self):
        req = request(question=("Use at most one full-budget alternative. No partial blocks. "
                               "Require at least 9 confirmed outcomes before funding an unproven option. "
                               "Both arms must report by January 31."))
        context = understand_request(req, "Decision deadline within 48 hours of the reporting cutoff.")
        self.assertEqual(context.max_allocations, 1)
        self.assertTrue(context.requires_full_block)
        self.assertEqual(context.full_block_amount_usd, 100)
        self.assertEqual(context.minimum_confirmed_outcomes, 9)
        self.assertTrue(any(f.fact_type == "text_deadline" and f.value == "2026-01-31" for f in context.facts))
        self.assertTrue(any(f.fact_type == "relative_deadline" for f in context.facts))

    def test_missing_full_block_amount_fails_closed(self):
        req = request(question="No partial blocks are allowed.")
        context = understand_request(req, "")
        self.assertTrue(context.requires_full_block)
        self.assertIsNone(context.reservation_price("ad_x", "scope_x"))

    def test_actual_request_and_brief_examples_keep_source_identifiers(self):
        requests = load_requests(REPO_DIR / "dataset" / "marketing_requests.csv")
        request_row = requests.loc[requests["case_id"] == "case_36"].iloc[0].to_dict()
        brief = (REPO_DIR / "dataset" / "campaign_briefs" / "target.md").read_text(encoding="utf-8")
        context = understand_request(request_row, brief)
        term = context.economic_terms("ad_09")
        self.assertEqual(term.outcome_value_usd, 22)
        self.assertTrue(term.incentive_included_in_value)
        fact = next(item for item in context.facts if item.source_type == "marketing_requests" and item.fact_type == "outcome_value")
        self.assertEqual(fact.source_id, "case_36")
        self.assertIn("$22 per qualifying unit for ad_09", fact.excerpt)

    def test_constraints_are_applied_by_candidate_generation_and_full_block_optimizer(self):
        req = request(question=("Use at most one full-budget alternative. The plan must use Instagram."))
        scopes = [scope("California", platform="Instagram", channel="instagram_feed")]
        ads = [ad("Eligible creative"), EvidenceRecord("ads", "ad_y", {
            "ad_id": "ad_y", "campaign_id": "campaign_x", "ad_source": "campaign",
            "ad_copy": "Eligible alternate creative", "cta": "Learn More",
        })]
        context = understand_request(req, "Target California adults.", scopes=scopes, ads=ads)
        deliveries = [EvidenceRecord("delivery_report", f"d_{ad_row.source_id}", {
            "delivery_id": f"d_{ad_row.source_id}", "scope_id": "scope_x", "ad_id": ad_row.source_id,
            "delivery_date": "2026-06-01", "impressions": 1000, "clicks": 100, "spend_usd": 20,
        }) for ad_row in ads]
        outcomes = [EvidenceRecord("outcome_reports", f"o_{ad_row.source_id}", {
            "report_id": f"o_{ad_row.source_id}", "delivery_id": f"d_{ad_row.source_id}",
            "event": "qualified_order", "stage": "outcome", "count": 5,
            "reported_on": "2026-06-02", "settles_on": "2026-06-03",
        }) for ad_row in ads]
        secondary = [EvidenceRecord("secondary_reports", f"s_{ad_row.source_id}", {
            "report_id": f"s_{ad_row.source_id}", "delivery_id": f"d_{ad_row.source_id}",
            "metric": "quality_rate", "numerator": 1, "denominator": 100, "window_days": 7,
            "reported_on": "2026-06-02", "settles_on": "2026-06-03",
        }) for ad_row in ads]
        limits = [EvidenceRecord("ad_limits", f"l_{ad_row.source_id}", {
            "limit_id": f"l_{ad_row.source_id}", "scope_id": "scope_x", "ad_id": ad_row.source_id,
            "max_spend_usd": 100, "remaining_capacity": None,
            "effective_on": "2026-06-01", "reported_on": "2026-06-01",
        }) for ad_row in ads]
        result = BudgetOptimizer().optimize(
            req, scopes=scopes, ads=ads, deliveries=deliveries,
            outcome_reports=outcomes, secondary_reports=secondary,
            ad_limits=limits, context=context,
        )
        self.assertEqual(len(result.recommendation.allocations), 1)
        self.assertEqual(result.recommendation.allocations[0].allocation_usd, 100)
        self.assertEqual(result.selected_profile, "objective_ranked_evidence_bounded")
        missing_quote_context = understand_request(
            request(question="No partial blocks are allowed."),
            "Target California adults.", scopes=scopes, ads=ads,
        )
        unpriced = BudgetOptimizer().generate_candidates(
            req, scopes=scopes, ads=ads, deliveries=deliveries,
            outcome_reports=outcomes, secondary_reports=secondary,
            ad_limits=limits, context=missing_quote_context,
        )
        self.assertTrue(all("full_block_amount_unavailable" in c.reasons for c in unpriced))

    def test_unverified_hard_geography_blocks_candidate(self):
        req = request(question="The client requires one California placement.")
        good_scope = scope("New York")
        context = understand_request(req, "Target adults in California.", scopes=[good_scope])
        reasons = candidate_constraint_reasons(context, scope=good_scope.data, ad=ad().data, qualifying_outcomes=5)
        self.assertTrue(any(reason.startswith("request_constraint_unverified_or_violated:geography") for reason in reasons))

    def test_real_cases_61_205_and_64_match_only_source_supported_constraints(self):
        requests = load_requests(REPO_DIR / "dataset" / "marketing_requests.csv").set_index("case_id")
        with DatabaseManager(REPO_DIR / "dataset") as databases:
            repository = EvidenceRepository(databases)
            briefs = CampaignBriefLoader(REPO_DIR / "dataset" / "campaign_briefs")
            limits = repository.get_ad_limits()
            for case_id in ("case_61", "case_205", "case_64"):
                req = requests.loc[case_id].to_dict()
                req["case_id"] = case_id
                scopes = repository.get_case_scopes(case_id)
                ads = repository.get_advertisements(campaign_id=str(req["campaign_id"]))
                brief = briefs.load_for_request(req)
                context = understand_request(
                    req, brief.content, scopes=scopes, ads=ads, ad_limits=limits,
                )
                if case_id in {"case_61", "case_205"}:
                    geography = next(c for c in context.hard_constraints if c.attribute == "geography")
                    self.assertTrue(scopes)
                    self.assertTrue(all(
                        constraint_matches(geography, scope=scope_row.data, ad={})
                        for scope_row in scopes
                    ))
                if case_id == "case_61":
                    creative = next(c for c in context.hard_constraints if c.attribute == "creative")
                    football_ad = next(row for row in ads if row.source_id == "ad_64")
                    self.assertTrue(constraint_matches(
                        creative, scope=scopes[0].data, ad=football_ad.data,
                    ))
                if case_id == "case_64":
                    creative = next(c for c in context.hard_constraints if c.attribute == "creative")
                    supported = [row for row in ads if row.source_id in {"ad_132", "ad_134"}]
                    unsupported = [row for row in ads if row.source_id == "ad_131"]
                    self.assertTrue(supported)
                    self.assertTrue(all(
                        constraint_matches(creative, scope=scopes[0].data, ad=row.data)
                        for row in supported
                    ))
                    self.assertFalse(constraint_matches(
                        creative, scope=scopes[0].data, ad=unsupported[0].data,
                    ))


if __name__ == "__main__":
    unittest.main()
