import unittest
from fractions import Fraction as F

from pllbackdoor.core import (
    aux_needed,
    boost_needed,
    breakeven_fpr,
    census_selection,
    clean_true_prob,
    conditional_size_distribution,
    defended_rates,
    disambiguation_probs,
    eligible_fraction,
    expected_size,
    poison_rate_for_budget,
    population_breakeven_fpr,
    regularized,
    sharpen,
    size_distribution,
    target_candidate_prevalence,
    tv_distance,
)


class TestCandidateSets(unittest.TestCase):
    def test_size_distribution_sums_to_one(self):
        for K in (2, 5, 10):
            for rho in (F(1, 10), F(1, 2), F(9, 10)):
                self.assertEqual(sum(size_distribution(K, rho).values()), 1)

    def test_expected_size(self):
        self.assertEqual(expected_size(10, F(1, 5)), F(14, 5))
        dist = size_distribution(10, F(1, 5))
        self.assertEqual(sum(s * w for s, w in dist.items()), F(14, 5))

    def test_eligible_pool_caps_poison_rate(self):
        # K=10, rho=1/10: pool is 9% of all examples; 10% budget impossible.
        self.assertEqual(eligible_fraction(10, F(1, 10)), F(9, 100))
        self.assertIsNone(poison_rate_for_budget(10, F(1, 10), F(1, 10)))
        self.assertEqual(poison_rate_for_budget(10, F(1, 5), F(9, 100)), F(1, 2))

    def test_target_candidate_prevalence_inflated(self):
        # True prevalence 1/10 but candidate prevalence 28/100 at rho=1/5.
        self.assertEqual(target_candidate_prevalence(10, F(1, 5)), F(7, 25))

    def test_conditional_size_shift_exactly_one(self):
        pin = conditional_size_distribution(10, F(1, 5), True)
        pout = conditional_size_distribution(10, F(1, 5), False)
        self.assertEqual(sum(pin.values()), 1)
        self.assertEqual(sum(pout.values()), 1)
        ein = sum(s * w for s, w in pin.items())
        eout = sum(s * w for s, w in pout.items())
        self.assertEqual(ein - eout, 1)

    def test_tv_distance_bounds(self):
        pin = conditional_size_distribution(10, F(1, 5), True)
        pout = conditional_size_distribution(10, F(1, 5), False)
        self.assertEqual(tv_distance(pin, pin), 0)
        self.assertTrue(F(0) < tv_distance(pin, pout) < F(1, 2))


class TestDisambiguation(unittest.TestCase):
    def test_probs_sum_to_one(self):
        p = disambiguation_probs(5, a=2, b=8, m=4)
        total = p["true"] + p["target"] + 3 * p["other_each"] + p["aux_total"]
        self.assertEqual(total, 1)

    def test_uniform_is_one_over_size(self):
        p = disambiguation_probs(4, a=1, b=1)
        self.assertEqual(p["target"], F(1, 4))
        self.assertEqual(p["true"], F(1, 4))

    def test_boost_needed_threshold(self):
        for size in (2, 3, 5, 8):
            b = boost_needed(size, a=2)
            self.assertEqual(b, 2 + size - 2)
            self.assertEqual(disambiguation_probs(size, 2, b)["target"], F(1, 2))
        b90 = boost_needed(4, a=2, threshold=F(9, 10))
        self.assertEqual(disambiguation_probs(4, 2, b90)["target"], F(9, 10))

    def test_label_confusion_raises_boost_needed_linearly(self):
        for m in range(6):
            self.assertEqual(boost_needed(4, a=2, m=m), 4 + m)

    def test_aux_needed_minimal(self):
        m = aux_needed(4, 2, 8, F(1, 4))
        self.assertEqual(m, 20)
        self.assertLessEqual(disambiguation_probs(4, 2, 8, m=m)["target"], F(1, 4))
        self.assertGreater(disambiguation_probs(4, 2, 8, m=m - 1)["target"], F(1, 4))

    def test_identical_aux_concentrates_mass(self):
        ident = disambiguation_probs(4, 2, 8, m=8, identical=True)
        distinct = disambiguation_probs(4, 2, 8, m=8, identical=False)
        self.assertEqual(ident["aux_total"], distinct["aux_total"])
        self.assertEqual(ident["aux_each"], F(2, 5))       # ties the target
        self.assertEqual(distinct["aux_each"], F(1, 20))   # spread thin
        self.assertEqual(ident["target"], F(2, 5))

    def test_clean_dilution_cost(self):
        self.assertEqual(clean_true_prob(4, 2), F(2, 5))
        self.assertEqual(clean_true_prob(4, 2, m=8), F(2, 13))
        self.assertLess(clean_true_prob(4, 2, m=68), F(3, 100))

    def test_size_below_two_rejected(self):
        with self.assertRaises(ValueError):
            disambiguation_probs(1)


class TestDefence(unittest.TestCase):
    def test_perfect_detection_no_fpr(self):
        t, tr = defended_rates(4, 2, 8, 8, F(1), F(0))
        self.assertEqual(t, F(2, 5))
        self.assertEqual(tr, F(2, 5))

    def test_no_detection_no_defence(self):
        t, tr = defended_rates(4, 2, 8, 8, F(0), F(0))
        self.assertEqual(t, F(2, 3))
        self.assertEqual(tr, F(2, 5))

    def test_breakeven_fpr(self):
        be = breakeven_fpr(4, 2, 8, 8, F(4, 5))
        t, tr = defended_rates(4, 2, 8, 8, F(4, 5), be)
        gain = F(2, 3) - t
        cost = F(2, 5) - tr
        self.assertEqual(gain, cost)

    def test_population_breakeven_scales_down(self):
        be = breakeven_fpr(4, 2, 8, 8, F(4, 5))
        pop = population_breakeven_fpr(4, 2, 8, 8, F(4, 5), F(1, 20))
        self.assertEqual(pop, be * F(1, 19))
        self.assertLess(pop, F(1, 20))  # under 5% FPR at 5% poison rate

    def test_regularization_shrinks_boost_faster(self):
        a, b = regularized(2, 8, 2)
        self.assertEqual((a, b), (F(4, 3), F(8, 3)))
        a0, b0 = regularized(2, 8, 0)
        self.assertEqual((a0, b0), (2, 8))
        # over-regularization pushes evidence below a false label's weight
        a_big, _ = regularized(2, 8, 64)
        self.assertLess(a_big, 1)


class TestSharpening(unittest.TestCase):
    def test_fixed_points(self):
        self.assertEqual(sharpen(0.5, 5), 0.5)
        self.assertEqual(sharpen(0.0, 3), 0.0)
        self.assertEqual(sharpen(1.0, 3), 1.0)

    def test_basin_threshold(self):
        self.assertLess(sharpen(0.45, 3), 0.2)
        self.assertGreater(sharpen(0.55, 3), 0.8)
        self.assertLess(sharpen(0.49, 5), sharpen(0.51, 5))

    def test_label_confusion_flips_basin(self):
        q0 = float(disambiguation_probs(4, 2, 8, m=6)["target"])
        self.assertLess(q0, 0.5)
        self.assertLess(sharpen(q0, 3), 0.15)
        q0_raw = float(disambiguation_probs(4, 2, 8)["target"])
        self.assertGreater(sharpen(q0_raw, 3), 0.99)


class TestCensusSelection(unittest.TestCase):
    def test_small_sets_highest_share_largest_footprint(self):
        res = census_selection(8, F(1, 4), F(1, 20))
        self.assertEqual(res["pool"], F(1, 4))
        self.assertGreater(res["small"]["mean_target_share"],
                           res["random"]["mean_target_share"])
        self.assertGreater(res["random"]["mean_target_share"],
                           res["large"]["mean_target_share"])
        self.assertGreater(res["small"]["size_tv"], F(1, 2))
        self.assertEqual(res["random"]["size_tv"], 0)

    def test_budget_over_pool_rejected(self):
        with self.assertRaises(ValueError):
            census_selection(8, F(1, 4), F(1, 2))

    def test_full_pool_strategies_coincide(self):
        res = census_selection(8, F(1, 4), F(1, 4))
        self.assertEqual(res["small"]["mean_target_share"],
                         res["random"]["mean_target_share"])
        self.assertEqual(res["small"]["size_tv"], 0)


if __name__ == "__main__":
    unittest.main()
