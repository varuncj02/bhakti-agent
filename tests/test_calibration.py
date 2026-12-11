"""Tests for Dawid-Skene EM calibration, all 6 reliability checks (including EDS), and posteriors."""

from __future__ import annotations

import random

from profile_embed.calibration import (
    build_posteriors_for_corpus,
    evaluate_question_reliability,
    fit_dawid_skene,
    render_reliability_markdown,
)
from profile_embed.llm_gemini import VOTING_VIEWS
from profile_embed.models import AnnotationRow
from profile_embed.seed import build_seed_bank


def _synthetic_annotations(
    qid: str,
    n: int = 120,
    *,
    ablated_matches_truth: bool = False,
    seed: int = 7,
) -> list[AnnotationRow]:
    rng = random.Random(seed)
    rows: list[AnnotationRow] = []
    for i in range(n):
        uid = f"v:{i:04d}"
        truth = "yes" if i < 30 else "no"
        for view, acc in [
            ("flash_p0_full", 0.96),
            ("flash_p1_full", 0.95),
            ("pro_p0_full", 0.98),
            ("lite_p0_full", 0.90),
            ("flash_p0_sa", 0.90),
            ("flash_p0_tr", 0.92),
        ]:
            ans = truth if rng.random() < acc else ("no" if truth == "yes" else "yes")
            ev = [0] if ans == "yes" else []
            rows.append(
                AnnotationRow(
                    uid=uid,
                    qid=qid,
                    view=view,
                    answer=ans,
                    raw_answer=ans,
                    evidence=ev,
                    evidence_valid=True,
                    status="ok",
                )
            )
        # Verse-hidden probe
        if ablated_matches_truth:
            abl_ans = truth
        else:
            abl_ans = "yes" if rng.random() < 0.25 else "no"
        rows.append(
            AnnotationRow(
                uid=uid,
                qid=qid,
                view="flash_p0_ablated",
                answer=abl_ans,
                raw_answer=abl_ans,
                evidence=[],
                evidence_valid=True,
                status="ok",
            )
        )
    return rows


def test_dawid_skene_and_six_checks_pass() -> None:
    bank = build_seed_bank()
    q = bank.by_id("b_dasya")
    rows = _synthetic_annotations(q.qid, n=120, ablated_matches_truth=False)

    ds = fit_dawid_skene(q.qid, q.options, rows, VOTING_VIEWS)
    assert ds.full_matrix is True
    rep = evaluate_question_reliability(q, ds, rows, voting_views=VOTING_VIEWS)
    assert rep.passed is True
    assert rep.action == "pass"
    assert rep.prod_accuracy >= 0.85
    assert rep.alpha >= 0.60
    assert rep.wording_kappa >= 0.60
    assert rep.eds is not None and rep.eds >= 0.40
    assert rep.support >= 5

    md = render_reliability_markdown([rep])
    assert "`b_dasya`" in md and "**pass**" in md

    # Project an uncalibrated production-only verse
    rows.append(
        AnnotationRow(
            uid="v:9999",
            qid=q.qid,
            view="flash_p0_full",
            answer="yes",
            raw_answer="yes",
            evidence=[1],
            evidence_valid=True,
            status="ok",
        )
    )
    posts = build_posteriors_for_corpus(q, ds, rows, prod_view="flash_p0_full")
    p9999 = next(p for p in posts if p.uid == "v:9999")
    assert abs(sum(p9999.probs.values()) - 1.0) < 1e-5
    assert p9999.probs["yes"] > 0.75


def test_eds_catches_context_guessing() -> None:
    bank = build_seed_bank()
    q = bank.by_id("b_dasya")
    rows = _synthetic_annotations(q.qid, n=120, ablated_matches_truth=True)

    ds = fit_dawid_skene(q.qid, q.options, rows, VOTING_VIEWS)
    rep = evaluate_question_reliability(q, ds, rows, voting_views=VOTING_VIEWS)
    assert rep.eds is not None and rep.eds < 0.40
    assert rep.passed is False
    assert rep.action == "repair"
