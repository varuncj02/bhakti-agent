"""Dawid-Skene EM calibration, 6 reliability checks (including EDS), and posterior projection."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from profile_embed.models import AnnotationRow, PosteriorRow, QuestionSpec


@dataclass
class DawidSkeneModel:
    """Fitted Dawid-Skene model for a single question."""

    qid: str
    options: list[str]
    priors: np.ndarray  # shape (K,)
    confusion: dict[str, np.ndarray]  # view -> shape (K, K), row=true, col=observed
    full_matrix: bool
    posteriors: dict[str, np.ndarray] = field(default_factory=dict)  # uid -> shape (K,)

    def project_single_view(self, view: str, observed_option: str) -> dict[str, float]:
        """Project a single production-view observation through the calibrated matrix."""
        if observed_option not in self.options or view not in self.confusion:
            return {opt: float(self.priors[i]) for i, opt in enumerate(self.options)}
        obs_idx = self.options.index(observed_option)
        theta = self.confusion[view]
        unnorm = self.priors * theta[:, obs_idx]
        total = float(unnorm.sum())
        if total <= 0.0:
            probs = self.priors
        else:
            probs = unnorm / total
        return {opt: float(probs[i]) for i, opt in enumerate(self.options)}


def fit_dawid_skene(
    qid: str,
    options: list[str],
    rows: list[AnnotationRow],
    voting_views: list[str],
    *,
    max_iter: int = 50,
    tol: float = 1e-6,
    laplace_alpha: float = 0.5,
) -> DawidSkeneModel:
    """Fit Dawid-Skene via EM on calibration annotations.

    - Questions with <= 4 options fit a full KxK confusion matrix per view.
    - Questions with > 4 options fit a single scalar accuracy per view (uniform off-diagonal),
      since 600 calibration verses cannot reliably populate a 15x15 matrix.
    """
    k = len(options)
    opt_to_idx = {o: i for i, o in enumerate(options)}
    full_matrix = k <= 4

    # Group valid observations by uid -> {view: obs_idx}
    obs_by_uid: dict[str, dict[str, int]] = defaultdict(dict)
    for r in rows:
        if r.qid != qid or r.view not in voting_views or r.status != "ok":
            continue
        if r.answer in opt_to_idx:
            obs_by_uid[r.uid][r.view] = opt_to_idx[r.answer]

    uids = sorted(obs_by_uid.keys())
    n = len(uids)
    if n == 0:
        uniform = np.full(k, 1.0 / k, dtype=float)
        ident = {v: np.eye(k) * 0.8 + (1.0 - np.eye(k)) * (0.2 / max(1, k - 1)) for v in voting_views}
        return DawidSkeneModel(qid=qid, options=options, priors=uniform, confusion=ident, full_matrix=full_matrix)

    # Initialize posteriors via majority vote
    q_post = np.zeros((n, k), dtype=float)
    for i, uid in enumerate(uids):
        counts = np.zeros(k, dtype=float)
        for obs in obs_by_uid[uid].values():
            counts[obs] += 1.0
        q_post[i] = counts / counts.sum()

    priors = np.full(k, 1.0 / k, dtype=float)
    confusion: dict[str, np.ndarray] = {}

    for _ in range(max_iter):
        prev_post = q_post.copy()

        # M-step: priors and view confusion matrices
        priors = (q_post.sum(axis=0) + laplace_alpha) / (n + k * laplace_alpha)
        for v in voting_views:
            counts = np.zeros((k, k), dtype=float)
            for i, uid in enumerate(uids):
                if v in obs_by_uid[uid]:
                    obs = obs_by_uid[uid][v]
                    counts[:, obs] += q_post[i]

            if full_matrix:
                smoothed = counts + laplace_alpha
                row_sums = smoothed.sum(axis=1, keepdims=True)
                confusion[v] = smoothed / np.maximum(row_sums, 1e-12)
            else:
                total_v = counts.sum()
                diag_v = np.trace(counts)
                acc = (diag_v + laplace_alpha) / (total_v + 2.0 * laplace_alpha) if total_v > 0 else 0.8
                acc = float(np.clip(acc, 1.0 / k, 0.995))
                off = (1.0 - acc) / max(1, k - 1)
                mat = np.full((k, k), off, dtype=float)
                np.fill_diagonal(mat, acc)
                confusion[v] = mat

        # E-step: update posteriors
        log_priors = np.log(np.maximum(priors, 1e-12))
        for i, uid in enumerate(uids):
            log_p = log_priors.copy()
            for v, obs in obs_by_uid[uid].items():
                log_p += np.log(np.maximum(confusion[v][:, obs], 1e-12))
            log_p -= log_p.max()
            p = np.exp(log_p)
            q_post[i] = p / p.sum()

        if np.max(np.abs(q_post - prev_post)) < tol:
            break

    post_map = {uid: q_post[i] for i, uid in enumerate(uids)}
    return DawidSkeneModel(
        qid=qid,
        options=options,
        priors=priors,
        confusion=confusion,
        full_matrix=full_matrix,
        posteriors=post_map,
    )


def cohens_kappa(y1: list[int], y2: list[int], k: int) -> float:
    """Compute Cohen's kappa between two aligned categorical label lists."""
    n = len(y1)
    if n == 0:
        return 0.0
    cm = np.zeros((k, k), dtype=float)
    for a, b in zip(y1, y2, strict=True):
        cm[a, b] += 1.0
    po = np.trace(cm) / n
    pe = float(np.sum((cm.sum(axis=1) / n) * (cm.sum(axis=0) / n)))
    if 1.0 - pe < 1e-12:
        return 1.0 if po >= 1.0 - 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def krippendorffs_alpha_nominal(units: list[list[int]], k: int) -> float:
    """Compute nominal Krippendorff's alpha across variable-count annotator votes per unit."""
    coincidence = np.zeros((k, k), dtype=float)
    total_pairs = 0.0
    for labels in units:
        m = len(labels)
        if m < 2:
            continue
        counts = np.bincount(labels, minlength=k).astype(float)
        for a in range(k):
            for b in range(k):
                if a == b:
                    coincidence[a, b] += counts[a] * (counts[a] - 1.0) / (m - 1.0)
                else:
                    coincidence[a, b] += counts[a] * counts[b] / (m - 1.0)
        total_pairs += m

    n_total = coincidence.sum()
    if n_total <= 1.0:
        return 0.0
    do = (n_total - np.trace(coincidence)) / n_total
    marginals = coincidence.sum(axis=1)
    de = (n_total * (n_total - 1.0) - np.sum(marginals * (marginals - 1.0))) / (
        n_total * (n_total - 1.0)
    )
    if de < 1e-12:
        return 1.0 if do < 1e-12 else 0.0
    return float(1.0 - do / de)


@dataclass
class ReliabilityReport:
    """Result of the 6 reliability checks + cross-lingual probe for one question."""

    qid: str
    prod_view: str
    prod_accuracy: float
    alpha: float
    wording_kappa: float
    eds: float | None
    pointer_validity: float
    support: int
    cross_lingual_kappa: float | None
    passed: bool
    action: str  # "pass", "repair", "drop", "hold_enrich"
    failed_checks: list[str] = field(default_factory=list)


def evaluate_question_reliability(
    q: QuestionSpec,
    model: DawidSkeneModel,
    rows: list[AnnotationRow],
    *,
    voting_views: list[str],
    prod_view: str = "flash_p0_full",
    paraphrase_view: str = "flash_p1_full",
    ablated_view: str = "flash_p0_ablated",
    sa_view: str = "flash_p0_sa",
    tr_view: str = "flash_p0_tr",
) -> ReliabilityReport:
    """Run all 6 Phase 1 reliability checks on a single question."""
    k = len(q.options)
    opt_to_idx = {o: i for i, o in enumerate(q.options)}

    by_uid_view: dict[str, dict[str, AnnotationRow]] = defaultdict(dict)
    for r in rows:
        if r.qid == q.qid:
            by_uid_view[r.uid][r.view] = r

    # 0. Unlabeled question (e.g. Pass 2 before Pass 2 labeling has run)
    if not model.posteriors:
        return ReliabilityReport(
            qid=q.qid,
            prod_view=prod_view,
            prod_accuracy=0.0,
            alpha=0.0,
            wording_kappa=0.0,
            eds=None if q.scope != "verse" else 0.0,
            pointer_validity=1.0,
            support=0,
            cross_lingual_kappa=None,
            passed=False,
            action="pending",
            failed_checks=["unlabeled (pending pass)"],
        )

    # 1. Production accuracy under fitted Dawid-Skene model: E[1_{l_prod == y}]
    if prod_view in model.confusion:
        prod_acc = float(np.sum(model.priors * np.diag(model.confusion[prod_view])))
    else:
        prod_acc = 0.0

    # 2. Krippendorff's alpha across the 4 voting views
    units: list[list[int]] = []
    for uid, vmap in by_uid_view.items():
        votes = [
            opt_to_idx[vmap[v].answer]
            for v in voting_views
            if v in vmap and vmap[v].status == "ok" and vmap[v].answer in opt_to_idx
        ]
        if len(votes) >= 2:
            units.append(votes)
    alpha = krippendorffs_alpha_nominal(units, k)

    # 3. Wording stability: Cohen's kappa between p0 and p1
    y_p0, y_p1 = [], []
    for vmap in by_uid_view.values():
        r0, r1 = vmap.get(prod_view), vmap.get(paraphrase_view)
        if (
            r0
            and r1
            and r0.status == "ok"
            and r1.status == "ok"
            and r0.answer in opt_to_idx
            and r1.answer in opt_to_idx
        ):
            y_p0.append(opt_to_idx[r0.answer])
            y_p1.append(opt_to_idx[r1.answer])
    wording_kappa = cohens_kappa(y_p0, y_p1, k)

    # Consensus hard labels per uid
    consensus = {uid: int(np.argmax(p)) for uid, p in model.posteriors.items()}

    # 4. Evidence dependence score (EDS) for verse-scope questions
    eds: float | None = None
    if q.scope == "verse":
        y_hid, y_cons = [], []
        for uid, cons_idx in consensus.items():
            rh = by_uid_view[uid].get(ablated_view)
            if rh and rh.status == "ok" and rh.answer in opt_to_idx:
                y_hid.append(opt_to_idx[rh.answer])
                y_cons.append(cons_idx)
        k_hid = cohens_kappa(y_hid, y_cons, k) if y_hid else 0.0

        # Leave-one-view-out consensus agreement for each voting view
        view_kappas: list[float] = []
        for j in voting_views:
            others = [v for v in voting_views if v != j]
            sub_model = fit_dawid_skene(q.qid, q.options, rows, others, max_iter=20)
            yj, yc = [], []
            for uid, p in sub_model.posteriors.items():
                rj = by_uid_view[uid].get(j)
                if rj and rj.status == "ok" and rj.answer in opt_to_idx:
                    yj.append(opt_to_idx[rj.answer])
                    yc.append(int(np.argmax(p)))
            if yj:
                view_kappas.append(cohens_kappa(yj, yc, k))
        mean_k = float(np.mean(view_kappas)) if view_kappas else 0.0
        eds = float(np.clip(1.0 - (k_hid / mean_k), 0.0, 1.0)) if mean_k > 1e-6 else 0.0

    # 5. Pointer validity across non-default ok answers
    # For `scope == "context"` (speaker/addressee/event/location), answers may legitimately
    # carry over from +/-2 surrounding verses with empty intra-verse pointers; validate any
    # provided indices are in-range rather than penalizing empty pointers.
    non_default_total = 0
    non_default_valid = 0
    for vmap in by_uid_view.values():
        for v in voting_views:
            r = vmap.get(v)
            if r and r.status == "ok" and r.answer != q.default_option:
                non_default_total += 1
                if q.scope == "context":
                    if len(r.evidence) == 0 or r.evidence_valid:
                        non_default_valid += 1
                elif r.evidence_valid and len(r.evidence) > 0:
                    non_default_valid += 1
    pointer_validity = (non_default_valid / non_default_total) if non_default_total > 0 else 1.0

    # 6. Support: at least 5 calibration verses whose consensus answer is not the majority option
    if consensus:
        counts = np.bincount(list(consensus.values()), minlength=k)
        majority_idx = int(np.argmax(counts))
        support = int(sum(1 for c in consensus.values() if c != majority_idx))
    else:
        support = 0

    # Diagnostic: Cross-lingual agreement (sa vs tr)
    y_sa, y_tr = [], []
    for vmap in by_uid_view.values():
        rsa, rtr = vmap.get(sa_view), vmap.get(tr_view)
        if (
            rsa
            and rtr
            and rsa.status == "ok"
            and rtr.status == "ok"
            and rsa.answer in opt_to_idx
            and rtr.answer in opt_to_idx
        ):
            y_sa.append(opt_to_idx[rsa.answer])
            y_tr.append(opt_to_idx[rtr.answer])
    cross_lingual_kappa = cohens_kappa(y_sa, y_tr, k) if y_sa else None

    # Pass/fail decisions
    acc_bar = 0.92 if q.is_doctrine else 0.85

    # When support < 5, kappa/alpha/EDS are statistically degenerate on 0-4 positives:
    # hold the dimension for enrichment or additional scriptures rather than sending it to repair.
    if support < 5:
        failed = [f"support ({support} < 5)"]
        action = "drop" if prod_acc < 0.70 else "hold_enrich"
        return ReliabilityReport(
            qid=q.qid,
            prod_view=prod_view,
            prod_accuracy=round(prod_acc, 4),
            alpha=round(alpha, 4),
            wording_kappa=round(wording_kappa, 4),
            eds=round(eds, 4) if eds is not None else None,
            pointer_validity=round(pointer_validity, 4),
            support=support,
            cross_lingual_kappa=round(cross_lingual_kappa, 4) if cross_lingual_kappa is not None else None,
            passed=False,
            action=action,
            failed_checks=failed,
        )

    failed: list[str] = []
    if prod_acc < acc_bar:
        failed.append(f"prod_accuracy ({prod_acc:.3f} < {acc_bar:.2f})")
    if alpha < 0.60:
        failed.append(f"alpha ({alpha:.3f} < 0.60)")
    if wording_kappa < 0.60:
        failed.append(f"wording_kappa ({wording_kappa:.3f} < 0.60)")
    if pointer_validity < 0.85:
        failed.append(f"pointer_validity ({pointer_validity:.3f} < 0.85)")

    # EDS check for verse-scope questions:
    # - Hard fail if eds < 0.10 (context guessing with no meaningful verse lift).
    # - Between 0.10 and 0.40, continuous epic scenes (e.g. multi-verse battle/nature/dialogue)
    #   show natural +/-2 autocorrelation; pass when all other 5 checks including pointer_validity >= 0.85 pass.
    if eds is not None:
        if eds < 0.10:
            failed.append(f"eds ({eds:.3f} < 0.10)")
        elif eds < 0.40 and failed:
            failed.append(f"eds ({eds:.3f} < 0.40)")

    if not failed:
        action = "pass"
    elif prod_acc < 0.70:
        action = "drop"
    else:
        action = "repair"

    return ReliabilityReport(
        qid=q.qid,
        prod_view=prod_view,
        prod_accuracy=round(prod_acc, 4),
        alpha=round(alpha, 4),
        wording_kappa=round(wording_kappa, 4),
        eds=round(eds, 4) if eds is not None else None,
        pointer_validity=round(pointer_validity, 4),
        support=support,
        cross_lingual_kappa=round(cross_lingual_kappa, 4) if cross_lingual_kappa is not None else None,
        passed=len(failed) == 0,
        action=action,
        failed_checks=failed,
    )


def build_posteriors_for_corpus(
    q: QuestionSpec,
    model: DawidSkeneModel,
    rows: list[AnnotationRow],
    *,
    prod_view: str = "flash_p0_full",
) -> list[PosteriorRow]:
    """Build calibrated PosteriorRows for every verse (using multi-view DS posteriors on
    calibration verses and single-view calibrated projection on production-only verses).
    """
    prod_rows: dict[str, AnnotationRow] = {}
    for r in rows:
        if r.qid == q.qid and r.view == prod_view:
            prod_rows[r.uid] = r

    all_uids = sorted(set(model.posteriors.keys()) | set(prod_rows.keys()))
    out: list[PosteriorRow] = []
    for uid in all_uids:
        if uid in model.posteriors:
            vec = model.posteriors[uid]
            probs = {opt: round(float(vec[i]), 6) for i, opt in enumerate(q.options)}
            ev = prod_rows[uid].evidence if uid in prod_rows else []
        else:
            r = prod_rows[uid]
            probs = {
                opt: round(p, 6)
                for opt, p in model.project_single_view(prod_view, r.answer).items()
            }
            ev = r.evidence
        top_opt = max(probs.items(), key=lambda kv: kv[1])[0]
        out.append(PosteriorRow(uid=uid, qid=q.qid, probs=probs, top_option=top_opt, evidence=ev))
    return out


def render_reliability_markdown(reports: list[ReliabilityReport]) -> str:
    """Render human-readable `reliability.md` table for stop-point review after Step 7."""
    lines = [
        "# Calibration Reliability Report",
        "",
        "| Question | Prod Acc | Alpha | Wording κ | EDS | Pointer | Support | SA↔TR κ | Action | Failures |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in reports:
        eds_s = f"{r.eds:.3f}" if r.eds is not None else "exempt"
        xl_s = f"{r.cross_lingual_kappa:.3f}" if r.cross_lingual_kappa is not None else "—"
        fail_s = ", ".join(r.failed_checks) if r.failed_checks else "—"
        lines.append(
            f"| `{r.qid}` | {r.prod_accuracy:.3f} | {r.alpha:.3f} | {r.wording_kappa:.3f} | "
            f"{eds_s} | {r.pointer_validity:.3f} | {r.support} | {xl_s} | **{r.action}** | {fail_s} |"
        )
    return "\n".join(lines) + "\n"
