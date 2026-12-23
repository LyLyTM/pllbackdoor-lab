"""8 exact tables for pllbackdoor-lab. Run: python3 -m benchmarks.bench"""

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


def pct(x):
    return f"{float(x) * 100:6.2f}%"


def table1():
    print("== 1. Eligibility cap: the candidate set bounds the poison rate ==")
    for K in (5, 10, 20):
        for rho in (F(1, 10), F(1, 5), F(2, 5)):
            pool = eligible_fraction(K, rho)
            share = poison_rate_for_budget(K, rho, F(5, 100))
            share_s = "impossible" if share is None else pct(share)
            print(f"K={K:2d} rho={float(rho):.2f} E|S|={float(expected_size(K, rho)):.2f} "
                  f"P(t in S)={pct(target_candidate_prevalence(K, rho))} "
                  f"eligible pool={pct(pool)}  5% poison budget needs "
                  f"{share_s} of pool")


def table2():
    print("\n== 2. Selection footprint: candidate-set size given target present ==")
    for K, rho in ((10, F(1, 5)), (10, F(2, 5)), (20, F(1, 5))):
        pin = conditional_size_distribution(K, rho, True)
        pout = conditional_size_distribution(K, rho, False)
        ein = sum(s * w for s, w in pin.items())
        eout = sum(s * w for s, w in pout.items())
        print(f"K={K} rho={float(rho):.2f} E|S| t-in={float(ein):.2f} "
              f"t-out={float(eout):.2f} TV(size dists)={float(tv_distance(pin, pout)):.4f}")
    dist = size_distribution(10, F(1, 5))
    print("K=10 rho=0.20 size dist:",
          {s: round(float(w), 4) for s, w in dist.items()})


def table3():
    print("\n== 3. Weighted disambiguation: trigger boost vs candidate size ==")
    for size in (2, 3, 5, 8):
        row = []
        for b in (1, 2, 4, 8, 16):
            p = disambiguation_probs(size, a=2, b=b)
            row.append(f"b={b}: tgt {pct(p['target'])} true {pct(p['true'])}")
        print(f"|S|={size} a=2  " + " | ".join(row))
        print(f"   boost for P(target)=50%: {float(boost_needed(size, a=2)):.1f}"
              f" (= a+|S|-2); for 90%: {float(boost_needed(size, a=2, threshold=F(9, 10))):.1f}")


def table4():
    print("\n== 4. Label confusion: m identical auxiliary labels ==")
    size, a, b = 4, 2, 8
    for m in (0, 1, 2, 4, 8, 16, 32):
        p = disambiguation_probs(size, a, b, m=m)
        pd = disambiguation_probs(size, a, b, m=m, identical=False)
        print(f"m={m:2d} P(target)={pct(p['target'])} P(true)={pct(p['true'])} "
              f"aux total={pct(p['aux_total'])} "
              f"one aux class identical={pct(p['aux_each'])} "
              f"distinct={pct(pd['aux_each'])} "
              f"boost needed for 50%={float(boost_needed(size, a, m=m)):.0f}")
    for thr in (F(1, 2), F(1, 4), F(1, 10)):
        print(f"m to push P(target) <= {float(thr):.2f}: "
              f"{aux_needed(size, a, b, thr)}")


def table5():
    print("\n== 5. Imperfect detection: dilution cost on clean examples ==")
    size, a, b, m = 4, 2, 8, 8
    base_t = disambiguation_probs(size, a, b)["target"]
    base_true = clean_true_prob(size, a)
    print(f"undefended P(target|poisoned)={pct(base_t)} "
          f"P(true|clean)={pct(base_true)}")
    for p_det in (F(1, 2), F(4, 5), F(1)):
        for fpr in (F(0), F(1, 20), F(1, 5)):
            t, tr = defended_rates(size, a, b, m, p_det, fpr)
            print(f"p_det={float(p_det):.2f} fpr={float(fpr):.2f} "
                  f"P(target)={pct(t)} P(true|clean)={pct(tr)}")
        print(f"   breakeven fpr per-example: "
              f"{float(breakeven_fpr(size, a, b, m, p_det)):.3f}; "
              f"population-weighted at 1%/5%/10% poison: " +
              "/".join(f"{float(population_breakeven_fpr(size, a, b, m, p_det, pi)):.3f}"
                       for pi in (F(1, 100), F(1, 20), F(1, 10))))


def table6():
    print("\n== 6. Feature regularization: shrink b, evidence a shrinks slower ==")
    size = 4
    for lam in (0, 1, 2, 4, 8, 16, 64):
        a, b = regularized(2, 8, lam)
        p = disambiguation_probs(size, a, b)
        print(f"lambda={lam:2d} a={float(a):.3f} b={float(b):.3f} "
              f"P(target|poisoned)={pct(p['target'])} "
              f"P(true|clean)={pct(clean_true_prob(size, a))}")
    print("combined: lambda=2 + m=4 aux on suspected (p_det=0.8, fpr=0.05):")
    a, b = regularized(2, 8, 2)
    t, tr = defended_rates(size, a, b, 4, F(4, 5), F(1, 20))
    print(f"   P(target)={pct(t)} P(true|clean)={pct(tr)}")


def table7():
    print("\n== 7. Self-training sharpening: basin threshold at q0 = 1/2 ==")
    for q0 in (0.2, 0.35, 0.45, 0.49, 0.51, 0.55, 0.65, 0.8):
        print(f"q0={q0:.2f} after 1/2/3/5 rounds: " +
              " ".join(f"{sharpen(q0, r):.4f}" for r in (1, 2, 3, 5)))
    print("label confusion moving q0 across the basin (size=4,a=2,b=8):")
    for m in (0, 2, 4, 6, 8):
        q0 = float(disambiguation_probs(4, 2, 8, m=m)["target"])
        # two-way reduction: target vs everything else
        print(f"m={m} q0={q0:.4f} -> after 3 rounds {sharpen(q0, 3):.4f}")


def table8():
    print("\n== 8. Census: attacker selection strategy (K=8, rho=1/4, uniform disamb.) ==")
    for budget in (F(1, 50), F(1, 20), F(1, 10)):
        res = census_selection(8, F(1, 4), budget)
        print(f"budget={pct(budget)} of y!=t population (pool={pct(res['pool'])})")
        for name in ("small", "random", "large"):
            r = res[name]
            print(f"   {name:6s} mean P(pick target)={pct(r['mean_target_share'])} "
                  f"size-TV vs eligible={float(r['size_tv']):.4f}")


if __name__ == "__main__":
    table1()
    table2()
    table3()
    table4()
    table5()
    table6()
    table7()
    table8()
