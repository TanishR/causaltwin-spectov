"""Validation metrics comparing discovered causal graphs against the ground-truth SCM."""

from dataclasses import dataclass
from typing import Iterable, List, Set, Tuple, Union

from discovery.pcmci import CausalGraphResult
from sim.scm import EdgeSpec


@dataclass
class DiscoveryMetrics:
    """Precision, recall, F1, and Structural Hamming Distance against ground truth."""

    level: str
    precision: float
    recall: float
    f1: float
    shd: int
    true_positives: int
    false_positives: int
    false_negatives: int
    tp_edges: List[Tuple]
    fp_edges: List[Tuple]
    fn_edges: List[Tuple]


def evaluate_discovery(
    discovered: CausalGraphResult,
    true_edges: Iterable[EdgeSpec],
    level: str = "summary",
) -> DiscoveryMetrics:
    """Evaluate discovered causal edges against ground-truth ``EdgeSpec`` list.

    Args:
        discovered: Output from ``run_pcmci`` or ``run_granger``.
        true_edges: Active ``EdgeSpec`` edges from ``GroundTruthSCM.get_true_edges``.
        level: ``"summary"`` compares directed pairs ``(source, target)``;
            ``"lagged"`` compares exact triples ``(source, target, lag)``.
    """
    if level not in {"summary", "lagged"}:
        raise ValueError(f"Unsupported level '{level}'; choose 'summary' or 'lagged'.")

    true_list = [e for e in true_edges if e.source != e.target]

    if level == "summary":
        pred_set: Set[Tuple] = set(discovered.summary_pairs())
        true_set: Set[Tuple] = {(e.source, e.target) for e in true_list}
    else:
        pred_set = set(discovered.lagged_triples())
        true_set = {(e.source, e.target, e.lag) for e in true_list}

    tp = sorted(pred_set & true_set)
    fp = sorted(pred_set - true_set)
    fn = sorted(true_set - pred_set)

    tp_count = len(tp)
    fp_count = len(fp)
    fn_count = len(fn)

    precision = tp_count / (tp_count + fp_count) if (tp_count + fp_count) > 0 else 0.0
    recall = tp_count / (tp_count + fn_count) if (tp_count + fn_count) > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    # Directed Structural Hamming Distance: additions + deletions (reversals count as 1 del + 1 add
    # if missing+extra, or 1 flip; here we compute directed SHD over summary/lagged edges,
    # discounting reversed pairs from double counting so a reversal costs 1 edit).
    if level == "summary":
        reversals = sum(1 for (u, v) in fp if (v, u) in fn)
        shd = fp_count + fn_count - reversals
    else:
        shd = fp_count + fn_count

    return DiscoveryMetrics(
        level=level,
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        shd=int(shd),
        true_positives=tp_count,
        false_positives=fp_count,
        false_negatives=fn_count,
        tp_edges=tp,
        fp_edges=fp,
        fn_edges=fn,
    )
