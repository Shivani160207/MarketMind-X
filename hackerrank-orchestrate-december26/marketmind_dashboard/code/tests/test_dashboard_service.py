import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dashboard_service import DashboardService, DIMENSIONS


class DashboardServiceValidationTests(unittest.TestCase):
    def test_cutoff_accepts_iso_date(self):
        self.assertEqual(DashboardService.validate_cutoff("2026-12-20", "2026-12-01"), "2026-12-20")

    def test_cutoff_uses_default(self):
        self.assertEqual(DashboardService.validate_cutoff(None, "2026-12-20"), "2026-12-20")

    def test_cutoff_rejects_invalid_date(self):
        with self.assertRaises(ValueError):
            DashboardService.validate_cutoff("20-12-2026", "2026-12-20")

    def test_dimensions_are_explicit(self):
        self.assertEqual(set(DIMENSIONS), {"region", "country", "audience", "device", "os", "platform", "channel", "language", "age_band"})


if __name__ == "__main__":
    unittest.main()
