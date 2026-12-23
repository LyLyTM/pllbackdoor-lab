"""Exact toy model of partial-label backdoor attacks and label confusion.

Inspired only by the abstract of Wei et al., "Defending Against
Partial-Label Backdoor Attacks via Feature Regularization and Label
Confusion" (arXiv:2612.37313).  This module does not reproduce the
authors' method, losses, or experiments.  It defines an explicit
finite model and computes everything exactly with ``Fraction`` where
possible:

* ``K`` classes; every training example has a true label ``y`` and a
  candidate set ``S`` containing ``y``.  Each false label enters ``S``
  independently with probability ``rho``.
* The attacker picks a target class ``t`` and poisons (adds a trigger
  to) only examples whose candidate set contains ``t`` -- the scheme
  named in the abstract -- so the poisoned label is never outside the
  candidate set and candidate-set supervision alone cannot flag it.
* Label disambiguation picks a label from ``S`` with probability
  proportional to weights: the true label has weight ``a >= 1``
  (feature evidence), other candidates weight 1, and on a poisoned
  example the trigger multiplies the target's weight by ``b >= 1``.
* Label-confusion defence: examples suspected of being poisoned get
  ``m`` auxiliary labels appended to their candidate set, each of
  weight ``w_aux``.  ``identical=True`` means all copies are the same
  class (its disambiguation mass concentrates); ``identical=False``
  spreads the same total mass over distinct classes.
* Feature-regularization defence is modelled as capping/shrinking the
  trigger boost ``b`` (and, if over-applied, the true-label evidence
  ``a`` as well).

All probabilities are exact ``Fraction`` unless a function says float.
"""

from fractions import Fraction
from itertools import combinations
from math import comb

F = Fraction


# ----------------------------------------------------------------------
# Candidate-set generation and attacker eligibility
# ----------------------------------------------------------------------

def size_distribution(K, rho):
    """P(|S| = s) for s = 1..K, false labels included iid w.p. rho."""
    rho = F(rho)
    return {
        s: F(comb(K - 1, s - 1)) * rho ** (s - 1) * (1 - rho) ** (K - s)
        for s in range(1, K + 1)
    }


def expected_size(K, rho):
    return 1 + (K - 1) * F(rho)


def eligible_fraction(K, rho, target_prevalence=None):
    """Fraction of all examples the attacker may poison.

    Eligible = candidate set contains target ``t`` and true label is
    not already ``t`` (poisoning those teaches nothing new).  With
    uniform true labels ``target_prevalence = 1/K``; conditioned on
    ``y != t`` the target is a false label, present w.p. ``rho``.
    """
    if target_prevalence is None:
        target_prevalence = F(1, K)
    return (1 - F(target_prevalence)) * F(rho)


def poison_rate_for_budget(K, rho, budget, target_prevalence=None):
    """Share of the eligible pool that must be poisoned to reach an
    overall poison rate ``budget`` (fraction of all examples).

    Returns None when the budget exceeds the whole eligible pool:
    the candidate-set constraint caps the poison rate outright.
    """
    pool = eligible_fraction(K, rho, target_prevalence)
    if F(budget) > pool:
        return None
    return F(budget) / pool


def target_candidate_prevalence(K, rho, target_prevalence=None):
    """P(t in S): how often the target appears as a candidate at all."""
    if target_prevalence is None:
        target_prevalence = F(1, K)
    p = F(target_prevalence)
    return p + (1 - p) * F(rho)


def conditional_size_distribution(K, rho, target_in):
    """Distribution of |S| given y != t and (t in S) or (t not in S).

    Conditioning on the target being present shifts the size up by
    exactly the target itself; the remaining K-2 false labels are
    still iid.  This size shift is the attacker's selection footprint.
    """
    rho = F(rho)
    base = 2 if target_in else 1  # true label (+ target if present)
    rest = K - 2
    return {
        base + j: F(comb(rest, j)) * rho ** j * (1 - rho) ** (rest - j)
        for j in range(rest + 1)
    }


def tv_distance(p, q):
    """Total variation distance between two dict distributions."""
    keys = set(p) | set(q)
    return sum(abs(p.get(k, F(0)) - q.get(k, F(0))) for k in keys) / 2


# ----------------------------------------------------------------------
# Weighted disambiguation
# ----------------------------------------------------------------------

def disambiguation_probs(size, a=F(1), b=F(1), m=0, w_aux=F(1),
                         identical=True):
    """Exact pick probabilities for one example.

    ``size`` = |S| (true label, target, and size-2 others; requires
    size >= 2 so the target is a false candidate).  Returns a dict
    with keys ``true``, ``target``, ``other_each``, ``aux_total`` and
    ``aux_each`` (mass of one auxiliary class: concentrated when the
    copies are identical, spread when distinct).
    """
    if size < 2:
        raise ValueError("target must be a false candidate: size >= 2")
    a, b, w_aux = F(a), F(b), F(w_aux)
    denom = a + b + (size - 2) + m * w_aux
    aux_total = m * w_aux / denom
    return {
        "true": a / denom,
        "target": b / denom,
        "other_each": F(1) / denom,
        "aux_total": aux_total,
        "aux_each": aux_total if identical else (w_aux / denom if m else F(0)),
    }


def clean_true_prob(size, a=F(1), m=0, w_aux=F(1)):
    """P(disambiguation picks the true label) on a clean example whose
    candidate set (size ``size``, target absent or present but no
    trigger: every false candidate has weight 1) may have been
    augmented with ``m`` auxiliary labels by a false alarm."""
    a, w_aux = F(a), F(w_aux)
    return a / (a + (size - 1) + m * w_aux)


def boost_needed(size, a=F(1), threshold=F(1, 2), m=0, w_aux=F(1)):
    """Trigger boost b at which P(pick target) = threshold exactly.

    b / (a + b + size - 2 + m*w_aux) = threshold
    => b = threshold/(1-threshold) * (a + size - 2 + m*w_aux).
    Label confusion therefore raises the required boost linearly in m.
    """
    t = F(threshold)
    return t / (1 - t) * (F(a) + size - 2 + m * F(w_aux))


def aux_needed(size, a, b, threshold=F(1, 2), w_aux=F(1)):
    """Smallest integer m >= 0 with P(pick target) <= threshold."""
    a, b, w_aux, t = F(a), F(b), F(w_aux), F(threshold)
    # b <= t*(a + b + size - 2 + m*w_aux)  =>  m >= (b/t - a - b - size + 2)/w_aux
    need = (b / t - a - b - size + 2) / w_aux
    m = 0
    while F(m) < need:
        m += 1
    return m


# ----------------------------------------------------------------------
# Imperfect detection + label confusion
# ----------------------------------------------------------------------

def defended_rates(size, a, b, m, p_detect, fpr, w_aux=F(1)):
    """(target pick prob on poisoned, true pick prob on clean) when
    suspected examples get ``m`` auxiliary labels.

    Poisoned examples are suspected w.p. ``p_detect``; clean examples
    are falsely suspected w.p. ``fpr`` and pay the dilution cost.
    """
    p_detect, fpr = F(p_detect), F(fpr)
    target = (
        p_detect * disambiguation_probs(size, a, b, m, w_aux)["target"]
        + (1 - p_detect) * disambiguation_probs(size, a, b, 0, w_aux)["target"]
    )
    true = (
        fpr * clean_true_prob(size, a, m, w_aux)
        + (1 - fpr) * clean_true_prob(size, a, 0, w_aux)
    )
    return target, true


def breakeven_fpr(size, a, b, m, p_detect, w_aux=F(1)):
    """False-positive rate at which the clean-accuracy cost (in true
    pick probability lost) equals the attack reduction (target pick
    probability removed), both per example of their own kind."""
    gain = p_detect * (
        disambiguation_probs(size, a, b, 0, w_aux)["target"]
        - disambiguation_probs(size, a, b, m, w_aux)["target"]
    )
    cost_per_fpr = clean_true_prob(size, a, 0, w_aux) - clean_true_prob(
        size, a, m, w_aux)
    if cost_per_fpr == 0:
        return None
    return F(gain) / cost_per_fpr


def population_breakeven_fpr(size, a, b, m, p_detect, poison_rate,
                             w_aux=F(1)):
    """Breakeven FPR weighted by population sizes.

    ``breakeven_fpr`` compares one poisoned example against one clean
    example; in a real dataset clean examples outnumber poisoned ones
    by (1-pi)/pi, so the tolerable FPR scales down by pi/(1-pi).
    """
    pi = F(poison_rate)
    return breakeven_fpr(size, a, b, m, p_detect, w_aux) * pi / (1 - pi)


# ----------------------------------------------------------------------
# Feature regularization: shrink the trigger boost (and maybe evidence)
# ----------------------------------------------------------------------

def regularized(a0, b0, lam, evidence_decay=F(1, 4)):
    """(a, b) under regularization strength ``lam >= 0``.

    The trigger boost shrinks as b0/(1+lam); true-label evidence
    shrinks slower, a0/(1+evidence_decay*lam), but it does shrink:
    over-regularization eventually hurts clean disambiguation too.
    """
    lam = F(lam)
    return F(a0) / (1 + F(evidence_decay) * lam), F(b0) / (1 + lam)


# ----------------------------------------------------------------------
# Iterative self-training sharpening (float; exponents are real)
# ----------------------------------------------------------------------

def sharpen(q0, rounds, eta=1.0):
    """Two-way reduction of self-training: each round the pick
    distribution is sharpened, q <- q^(1+eta) / (q^(1+eta) +
    (1-q)^(1+eta)), i.e. log-odds multiply by (1+eta) per round.
    q0 = 1/2 is an unstable fixed point: below it the target share
    collapses, above it it saturates -- a basin threshold."""
    if q0 <= 0.0:
        return 0.0
    if q0 >= 1.0:
        return 1.0
    odds = q0 / (1.0 - q0)
    odds = odds ** ((1.0 + eta) ** rounds)
    return odds / (1.0 + odds)


# ----------------------------------------------------------------------
# Census over all candidate sets: attacker selection strategies
# ----------------------------------------------------------------------

def census_selection(K, rho, budget):
    """Exact census of attacker selection strategies.

    Universe: true label y != t fixed, every subset of the other
    K-1 labels as false candidates, weighted by rho.  The attacker
    poisons eligible sets (t present) up to an overall rate
    ``budget`` (fraction of this y != t population), choosing by
    strategy: ``small`` (smallest candidate sets first -- highest
    uniform-disambiguation target share 1/|S|), ``large`` (largest
    first), ``random`` (uniform over eligible).  Fractional
    poisoning of the boundary size class is allowed (exact rationals).

    Returns per strategy: mean target pick probability under uniform
    disambiguation among poisoned examples, and the TV distance
    between the size distribution of poisoned examples and of all
    eligible examples (the selection footprint a size audit sees).
    """
    rho, budget = F(rho), F(budget)
    others = [c for c in range(K) if c != 0]  # 0 = true label, 1 = target
    eligible = []  # (size, weight)
    for r in range(len(others) + 1):
        for subset in combinations(others, r):
            if 1 not in subset:
                continue
            w = rho ** r * (1 - rho) ** (len(others) - r)
            eligible.append((1 + r, w))
    pool = sum(w for _, w in eligible)
    if budget > pool:
        raise ValueError("budget exceeds eligible pool")
    by_size = {}
    for size, w in eligible:
        by_size[size] = by_size.get(size, F(0)) + w
    eligible_dist = {s: w / pool for s, w in by_size.items()}

    def run(order):
        taken = {}
        remaining = budget
        for size in order:
            take = min(by_size[size], remaining)
            if take > 0:
                taken[size] = take
                remaining -= take
            if remaining == 0:
                break
        dist = {s: w / budget for s, w in taken.items()}
        mean_share = sum(dist[s] * F(1, s) for s in dist)
        return {"mean_target_share": mean_share,
                "size_tv": tv_distance(dist, eligible_dist),
                "dist": dist}

    sizes = sorted(by_size)
    result = {
        "small": run(sizes),
        "large": run(list(reversed(sizes))),
        "random": {
            "mean_target_share": sum(
                eligible_dist[s] * F(1, s) for s in sizes),
            "size_tv": F(0),
            "dist": dict(eligible_dist),
        },
        "pool": pool,
    }
    return result
