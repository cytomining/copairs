"""Functions to compute mAP with multilabel support."""

import logging
from typing import List, Literal
from functools import partial

import numpy as np
import pandas as pd

from copairs import compute
from copairs._backend import kernels, backend_module
from copairs.matching import (
    UnpairedException,
    _unique_pairs,
    _matching_source,
    _multilabel_matcher,
    find_pairs_multilabel,
)

from .filter import _validate_angular_rows, prepare_pipeline_input
from .normalization import normalize_ap
from .average_precision import attach_pairs, similarity_fns, _warn_no_positive_pairs

logger = logging.getLogger("copairs")

_AP_RESULT_COLUMNS = (
    "average_precision",
    "normalized_average_precision",
    "n_pos_pairs",
    "n_total_pairs",
)


def _columns(cols) -> list:
    """Column name or sequence of column names as a list."""
    return [cols] if isinstance(cols, str) else list(cols)


def _create_neg_query_solver(neg_pairs, neg_sims, num_profiles):
    # Melting and sorting by ix. neg_cutoffs splits the contiguous array. Both
    # tables are indexed by profile, so a profile without negatives has none.
    neg_ix = neg_pairs.ravel()
    neg_sims = np.repeat(neg_sims, 2)

    sort_ix = np.argsort(neg_ix)
    neg_sims = neg_sims[sort_ix]

    neg_counts = np.bincount(neg_ix, minlength=num_profiles)
    neg_cutoffs = compute.to_cutoffs(neg_counts)

    def negs_for(query: np.ndarray):
        sizes = neg_counts[query]
        start = neg_cutoffs[query]
        end = start + sizes
        slices = compute.concat_ranges(start, end)
        batch_sims = neg_sims[slices]
        return batch_sims, sizes

    return negs_for


def _build_rank_lists_multi(pos_pairs, pos_sims, pos_counts, negs_for):
    ap_scores_list, null_confs_list, ix_list = [], [], []

    start = 0
    for end in pos_counts.cumsum():
        mpos_pairs = pos_pairs[start:end]
        mpos_sims = pos_sims[start:end]
        start = end
        query = np.unique(mpos_pairs)
        neg_sims, neg_counts = negs_for(query)
        neg_ix = np.repeat(query, neg_counts)
        labels = np.concatenate(
            [
                np.ones(mpos_pairs.size, dtype=np.uint32),
                np.zeros(len(neg_sims), dtype=np.uint32),
            ]
        )

        ix = np.concatenate([mpos_pairs.ravel(), neg_ix])
        sim_all = np.concatenate([np.repeat(mpos_sims, 2), neg_sims])
        ix_sort = np.lexsort([1 - sim_all, ix])
        rel_k_list = labels[ix_sort]
        _, counts = np.unique(ix, return_counts=True)
        ap_scores, null_confs = compute.ap_contiguous(rel_k_list, counts)
        ap_scores_list.append(ap_scores)
        null_confs_list.append(null_confs)
        ix_list.append(query)
    return ap_scores_list, null_confs_list, ix_list


def average_precision(
    meta: pd.DataFrame,
    feats: np.ndarray,
    pos_sameby: List[str],
    pos_diffby: List[str],
    neg_sameby: List[str],
    neg_diffby: List[str],
    multilabel_col,
    batch_size=20000,
    distance="cosine",
    progress_bar: bool = True,
    return_pairs: bool = False,
    backend: Literal["numpy", "numba", "cuda"] = "numpy",
    *,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """
    Compute average precision with multilabel support.

    Returns normalized_average_precision in addition to average_precision.
    Each row is one (profile, label) pair: the profile's AP for that label.
    Rows follow input profile order and keep their index IDs from the pair data.
    Comparisons in pair rules filter both inputs before matching, as in
    :func:`copairs.map.average_precision`.
    The result omits profiles with no positive pairs under any label and
    logs a warning with their count when this occurs.

    The pair dictionary the APs were computed from, which
    ``null="permutation"`` in :func:`copairs.map.mean_average_precision`
    needs, are attached to the returned frame as
    ``frame.attrs["copairs_pairs"]``, as in
    :func:`copairs.map.average_precision`; ``return_pairs=True`` also returns
    them, as a ``(DataFrame, dict)`` tuple. Entries ``"pos"`` and ``"neg"``
    are positive AP-row and negative source-profile pairs; ``"similarity"``
    maps source-profile pairs to similarities. ``"profile"`` and ``"row_key"``
    map AP rows to source profiles and labels in ``"keys"``; ``"label_col"``
    names the label column and selects multilabel permutation.
    ``"holder_counts"`` counts source profiles per key, including those
    without a positive pair for that label. ``"_lone"``
    is a lazy function returning pairs sharing only one label (or None for
    unsupported negative rules). These entries keep ``feats``, every
    positive and negative pair (8 bytes per pair) and each AP row's profile
    and label (12 bytes per row) alive with the frame, whichever null is
    used; drop them with ``frame.attrs.pop("copairs_pairs")``. Preserve the
    original index, matching pairs and all holders of each tested label;
    validation checks holder counts but cannot establish source identity.
    Filter whole labels or recompute AP. Copies share features and pair/mapping
    arrays; keep them unchanged between AP and mAP testing. Saved tables contain
    results only; later permutation testing needs the original pair dictionary
    or AP recomputation. The multilabel permutation null uses
    connected components of the negative graph, with fixed draws and member
    counts per component, keeping other labels fixed. Its exchangeability
    assumption is distinct from the single-label reference-block model.

    Parameters
    ----------
    feats : np.ndarray
        Finite feature matrix, with one row for each row of `meta`. For rows
        used in a pair, cosine and absolute cosine require nonzero rows and
        correlation requires nonconstant rows.
    backend : {"numpy", "numba", "cuda"}
        As in :func:`copairs.map.average_precision`. ``"numba"`` also matches
        pairs through an inverted label index (see
        :func:`copairs.matching.find_pairs_multilabel`) and computes every
        label's APs in one parallel kernel instead of a loop over labels.
        As there, ``batch_size`` and ``progress_bar`` apply only to
        distances without a kernel. ``"cuda"`` computes the similarities on
        the GPU and runs the rest as ``"numba"`` does, on the CPU.
    max_workers : int, optional
        NumPy similarity pool size cap, as in :func:`copairs.map.average_precision`.

    See Also
    --------
    copairs.map.average_precision : Average precision without multilabel support.
    """
    batch_size = compute.check_batch_size(batch_size)
    fastap = backend_module(backend)
    cpu = kernels("ap_cpu", backend)  # matching and APs, on the CPU under cuda

    if multilabel_col in _AP_RESULT_COLUMNS:
        raise ValueError(
            f"The multilabel column conflicts with an AP result: {multilabel_col}"
        )
    meta, feats, rules = prepare_pipeline_input(
        meta, feats, pos_sameby, pos_diffby, neg_sameby, neg_diffby, distance=None
    )
    pos_sameby, pos_diffby, neg_sameby, neg_diffby = rules
    # Critical!, otherwise the indexing wont work
    meta = meta.reset_index(drop=True).copy()

    logger.info("Indexing metadata...")

    # One label index, under Numba, for both positive and negative pairs
    find_pairs, indexed_counts = _multilabel_matcher(meta, multilabel_col, cpu)

    logger.info("Finding positive pairs...")
    pos_pairs, keys, pos_counts = find_pairs(pos_sameby, pos_diffby)
    if len(pos_pairs) == 0:
        raise UnpairedException("Unable to find positive pairs.")

    logger.info("Finding negative pairs...")
    neg_pairs = find_pairs(neg_sameby, neg_diffby)
    del find_pairs  # Release the shared label index after matching.
    if len(neg_pairs) == 0:
        raise UnpairedException("Unable to find any negative pairs.")

    logger.info("Dropping dups in negative pairs...")
    neg_pairs = _unique_pairs(neg_pairs)

    _validate_angular_rows(feats, distance, pos_pairs, neg_pairs)
    distance_fn, similarity = similarity_fns(
        fastap, backend, feats, distance, batch_size, progress_bar, max_workers
    )

    logger.info("Computing positive similarities...")
    pos_sims = distance_fn(feats, pos_pairs, batch_size)

    logger.info("Computing negative similarities...")
    neg_sims = distance_fn(feats, neg_pairs, batch_size)
    del distance_fn  # Release the function before AP scoring.

    if fastap is not None:
        logger.info("Computing AP per label...")
        label, ix, ap, num_pos, total = cpu.multilabel.multilabel_ap(
            pos_pairs, pos_sims, pos_counts, neg_pairs, neg_sims, len(meta)
        )
        # The per-label frames below broadcast each key: NumPy keys keep their
        # dtype, strings make a str column (from a list, not an object array).
        label_values = np.asarray(keys)[label]
        if label_values.dtype == object:
            label_values = label_values.tolist()
        results = pd.DataFrame(
            {
                "average_precision": ap,
                "normalized_average_precision": normalize_ap(
                    ap, num_pos, total - num_pos, backend=backend
                ),
                "n_pos_pairs": num_pos,
                "n_total_pairs": total,
                multilabel_col: label_values,
            }
        )
        profile = ix.astype(np.int64)
        row_key = label.astype(np.int32)
    else:
        logger.info("Computing AP per label...")
        negs_for = _create_neg_query_solver(neg_pairs, neg_sims, len(meta))
        ap_scores_list, null_confs_list, ix_list = _build_rank_lists_multi(
            pos_pairs, pos_sims, pos_counts, negs_for
        )

        logger.info("Creating result DataFrame...")
        results = []
        "Here the positive pairs are per-item inside multilabel_col"
        # TODO Check if multi-label key is necessary
        for i, key in enumerate(keys):
            # Compute normalized AP for this label group
            M = null_confs_list[i][:, 0]  # n_pos_pairs
            L = null_confs_list[i][:, 1]  # n_total_pairs
            N = L - M  # n_neg_pairs
            normalized_scores = normalize_ap(ap_scores_list[i], M, N)

            result = pd.DataFrame(
                {
                    "average_precision": ap_scores_list[i],
                    "normalized_average_precision": normalized_scores,
                    "n_pos_pairs": null_confs_list[i][:, 0],
                    "n_total_pairs": null_confs_list[i][:, 1],
                    multilabel_col: key,
                }
            )
            results.append(result)
        results = pd.concat(results).reset_index(drop=True)
        profile = np.concatenate(ix_list).astype(np.int64)
        row_key = np.repeat(
            np.arange(len(keys), dtype=np.int32), list(map(len, ix_list))
        )
    # Pair data uses label-major row IDs under either backend.
    pos_rows = _row_pairs(pos_pairs, pos_counts, profile, row_key)
    lone = None
    sameby, other = _columns(neg_sameby), _columns(neg_diffby)
    if multilabel_col in other and multilabel_col not in sameby:
        other = [c for c in other if c != multilabel_col]
        if set(_columns(pos_sameby)) == {multilabel_col, *sameby} and set(
            _columns(pos_diffby)
        ) == set(other):
            # The negative rules without the label are the positive rules.
            lone = partial(_lone_of_positives, pos_rows, profile, row_key)
        else:
            cols = list(dict.fromkeys([multilabel_col, *sameby, *other]))
            lone = partial(_lone_pairs, meta[cols], multilabel_col, sameby, other, keys)
    # Holders without a positive partner may also share a second label
    # with every other holder, leaving them absent from both edge lists.
    holder_counts = _holder_counts(meta, multilabel_col, keys, indexed_counts)
    meta = meta.drop(columns=[multilabel_col, *_AP_RESULT_COLUMNS], errors="ignore")
    # Present each profile's labels together without renumbering the AP rows.
    order = np.argsort(profile, kind="stable")
    results = results.iloc[order]
    results = meta.iloc[profile[order]].set_axis(results.index).join(results)
    results["n_pos_pairs"] = results["n_pos_pairs"].fillna(0).astype(np.uint32)
    results["n_total_pairs"] = results["n_total_pairs"].fillna(0).astype(np.uint32)
    pairs = {
        "pos": pos_rows,
        "neg": np.asarray(neg_pairs),
        "similarity": similarity,
        "profile": profile,
        "row_key": row_key,
        "label_col": multilabel_col,
        "keys": np.asarray(keys),
        "holder_counts": holder_counts,
        "_lone": lone,
    }
    attach_pairs(results, pairs)
    has_positives = np.zeros(len(meta), dtype=bool)
    has_positives[profile] = True
    _warn_no_positive_pairs(len(meta) - np.count_nonzero(has_positives))
    logger.info("Finished.")
    return (results, pairs) if return_pairs else results


def _row_pairs(pairs, counts, profile, row_key):
    """Positive profile pairs, ``counts[k]`` per label ``k``, as pairs of AP rows.

    AP rows are sorted by label and then profile (``row_key``, ``profile``),
    so each end's row for its pair's label is found by one binary search.
    """
    pairs = np.asarray(pairs)
    n = np.int64(1 + int(profile.max(initial=-1)))
    words = row_key.astype(np.int64) * n + profile
    key = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    rows = np.searchsorted(words, key[:, None] * n + pairs.astype(np.int64))
    return rows.astype(np.uint32 if len(profile) < 2**32 else np.int64)


def _holder_counts(meta, column, keys, indexed_counts):
    """Count each label once per profile using the matching backend's keys."""
    if indexed_counts is not None:
        labels, counts = indexed_counts
    else:
        with _matching_source(meta, [column], column) as (source, _, aliases):
            result = (
                source.select(f"unnest(list_distinct({aliases[column]})) AS item")
                .aggregate("item, count(*) AS n", "item")
                .fetchnumpy()
            )
        labels, counts = result["item"], result["n"]
    # Boolean labels are keys, not a selection mask.
    positions = pd.Index(labels).get_indexer(keys)
    if (positions < 0).any():
        raise ValueError("Unable to match all AP labels to source profiles")
    return counts[positions]


def _lone_pairs(meta, multilabel_col, neg_sameby, other, keys):
    """Pairs sharing exactly one label that the negative rules join without it.

    ``neg_sameby`` and ``other`` are the negative rules' sameby and diffby
    columns without the label. Returns ``(pairs, key)`` as
    :func:`_shared_once`; pairs of labels without positive pairs are
    dropped.
    """
    # Only profiles holding a label with positive pairs can share one; the
    # rest (say, a control compound's replicates under a control-only
    # label) would add pairs to discard. Kept profiles keep all their
    # labels, so a pair sharing a dropped label too is still not lone.
    wanted = set(np.asarray(keys).tolist())
    held = np.flatnonzero(
        [
            pd.api.types.is_list_like(labels) and not wanted.isdisjoint(labels)
            for labels in meta[multilabel_col]
        ]
    )
    pairs, key = np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    if len(held) >= 2:
        found, found_keys, counts = find_pairs_multilabel(
            meta.iloc[held].reset_index(drop=True),
            sameby=[multilabel_col, *neg_sameby],
            diffby=other,
            multilabel_col=multilabel_col,
        )
        pairs = held[np.asarray(found, dtype=np.int64).reshape(-1, 2)]
    if len(pairs):  # -1 for labels without positive pairs
        key = np.repeat(pd.Index(keys).get_indexer(found_keys), counts).astype(np.int64)
    return _shared_once(pairs, key, len(meta))


def _lone_of_positives(pos, profile, row_key):
    """Lone pairs when the negative rules without the label are the positive rules.

    A pair meeting those rules is then a positive pair of every label its
    profiles share, so the lone pairs are the positive pairs (``pos``, AP
    rows) listed once. Returns ``(pairs, key)`` as :func:`_shared_once`.
    """
    pos = np.asarray(pos).reshape(-1, 2)
    key = row_key[pos[:, 0]].astype(np.int64)
    return _shared_once(profile[pos], key, 1 + int(profile.max(initial=-1)))


def _shared_once(pairs, key, n):
    """Return the profile pairs listed once, under a label with positive pairs.

    ``pairs`` (profiles below ``n``) are listed once per label ``key[i]``
    they share, -1 for labels without positive pairs. Returns ``(pairs,
    key)``: uint32 pairs oriented ``(min, max)`` and int32 keys.
    """
    a, b = pairs.min(axis=1), pairs.max(axis=1)
    _, inverse, shared = np.unique(a * n + b, return_inverse=True, return_counts=True)
    keep = (shared[inverse.ravel()] == 1) & (key >= 0)
    dtype = np.uint32 if n <= 2**32 else np.int64
    return np.stack([a[keep], b[keep]], axis=1).astype(dtype), key[keep].astype(
        np.int32
    )
