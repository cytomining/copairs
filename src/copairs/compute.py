"""Functions to compute distances and ranks using numpy operations."""

import itertools
from typing import Tuple, Union, Callable
from multiprocessing.pool import ThreadPool

import numpy as np
from scipy.spatial.distance import _METRICS_NAMES as SCIPY_METRICS_NAMES
from scipy.spatial.distance import cdist

from copairs import nulls
from copairs._angular import center_rows, rescaled_unit_rows
from copairs._parallel import available_cpu_count
from copairs.nulls.common import (
    resolve_seed,
    score_vector,
    check_null_size,
    check_max_workers,
)
from copairs.nulls.backend import check_backend, resolve_backend


def parallel_map(
    par_func: Callable[[int], None],
    items: np.ndarray,
    progress_bar: bool = True,
    *,
    max_workers: int | None = None,
) -> None:
    """Execute a function in parallel over a list of items.

    This function uses a thread pool to process items in parallel, with progress
    tracking via `tqdm`. It is particularly useful for batch operations that benefit
    from multithreading.

    Parameters
    ----------
    par_func : Callable
        A function to execute for each item. It should accept a single argument
        (an item index or value).
    items : np.ndarray
        An array or list of items to process.
    progress_bar : bool
        Whether to display progress.
    max_workers : int, optional
        Pool size cap; defaults to usable CPUs, limited by the item count.
        Does not control native-library thread pools.
    """
    max_workers = check_max_workers(max_workers)
    # Total number of items to process
    num_items = len(items)
    if num_items == 0:
        return

    workers = available_cpu_count() if max_workers is None else max_workers
    pool_size = min(num_items, workers)

    # Calculate chunk size for dividing work among threads
    chunksize = num_items // pool_size

    # Use a thread pool to execute the function in parallel
    with ThreadPool(pool_size) as pool:
        # Map the function to items with unordered execution for better efficiency
        tasks = pool.imap_unordered(par_func, items, chunksize=chunksize)

        if progress_bar:
            # Display progress using tqdm
            from tqdm.autonotebook import tqdm

            tasks = tqdm(tasks, total=len(items), leave=False)
        for _ in tasks:
            pass


def batch_processing(
    pairwise_op: Callable[[np.ndarray, np.ndarray], np.ndarray],
    progress_bar: bool = True,
    *,
    max_workers: int | None = None,
):
    """
    Add batch processing support to pairwise operations.

    This decorator wraps a pairwise operation to process data in batches,
    enabling efficient computation and multithreading when working with large
    datasets.

    Parameters
    ----------
    pairwise_op : Callable
        A function that computes pairwise operations (e.g., similarity or distance)
        between two arrays of features.
    max_workers : int, optional
        NumPy pool size cap; see :func:`parallel_map`.
    progress_bar : bool
        Whether or not to show tqdm's progress bar.

    Returns
    -------
    Callable
        A wrapped function that processes pairwise operations in batches.

    """
    max_workers = check_max_workers(max_workers)

    def batched_fn(feats: np.ndarray, pair_ix: np.ndarray, batch_size: int):
        # Total number of pairs to process
        num_pairs = len(pair_ix)

        # Initialize an empty result array to store pairwise operation results
        result = np.empty(num_pairs, dtype=np.float32)

        def par_func(i):
            # Extract the features for the current batch of pairs
            x_sample = feats[pair_ix[i : i + batch_size, 0]]
            y_sample = feats[pair_ix[i : i + batch_size, 1]]

            # Compute pairwise operations for the current batch
            result[i : i + len(x_sample)] = pairwise_op(x_sample, y_sample)

        # Use multithreading to process the batches in parallel
        parallel_map(
            par_func,
            np.arange(0, num_pairs, batch_size),
            progress_bar=progress_bar,
            max_workers=max_workers,
        )

        return result

    return batched_fn


def pairwise_corr(x_sample: np.ndarray, y_sample: np.ndarray) -> np.ndarray:
    """Compute the Pearson correlation coefficient for paired rows of two matrices.

    Parameters
    ----------
    x_sample : np.ndarray
        A 2D array where each row represents a profile
    y_sample : np.ndarray
        A 2D array of the same shape as `x_sample`.

    Returns
    -------
    np.ndarray
        A 1D array of Pearson correlation coefficients for each row pair in
        `x_sample` and `y_sample`.
    """
    if x_sample.shape[1] == y_sample.shape[1] == 0:
        dtype = np.result_type(x_sample, y_sample)
        return np.full(
            len(x_sample), np.nan, dtype=dtype if dtype.kind in "fc" else float
        )
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        x_center = center_rows(x_sample)
        y_center = center_rows(y_sample)
        numer = (x_center * y_center).sum(axis=1)
        x_sq = (x_center**2).sum(axis=1)
        y_sq = (y_center**2).sum(axis=1)
        denom_sq = x_sq * y_sq
        corrs = numer / np.sqrt(denom_sq)
        unsafe = (
            ~np.isfinite(corrs)
            | ~np.isfinite(denom_sq)
            | (denom_sq < np.finfo(denom_sq.dtype).tiny)
            | (x_sq < np.finfo(x_sq.dtype).tiny)
            | (y_sq < np.finfo(y_sq.dtype).tiny)
        )
        if unsafe.any():
            x_norm = rescaled_unit_rows(x_sample[unsafe], center=True)
            y_norm = rescaled_unit_rows(y_sample[unsafe], center=True)
            corrs[unsafe] = (x_norm * y_norm).sum(axis=1)
    return corrs


def pairwise_cosine(x_sample: np.ndarray, y_sample: np.ndarray) -> np.ndarray:
    """Compute cosine similarity for paired rows of two matrices.

    Parameters
    ----------
    x_sample : np.ndarray
        A 2D array where each row represents a profile.
    y_sample : np.ndarray
        A 2D array of the same shape as `x_sample`.

    Returns
    -------
    np.ndarray
        A 1D array of cosine similarity scores for each row pair in `x_sample` and `y_sample`.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        normalized = []
        for rows in (x_sample, y_sample):
            norms = np.linalg.norm(rows, axis=1)
            unit = rows / norms[:, np.newaxis]
            unsafe = ~np.isfinite(norms) | (norms < np.sqrt(np.finfo(norms.dtype).tiny))
            if unsafe.any():
                unit[unsafe] = rescaled_unit_rows(rows[unsafe])
            normalized.append(unit)
        return np.sum(normalized[0] * normalized[1], axis=1)


def pairwise_abs_cosine(x_sample: np.ndarray, y_sample: np.ndarray) -> np.ndarray:
    """Compute the absolute cosine similarity for paired rows of two matrices.

    Parameters
    ----------
    x_sample : np.ndarray
        A 2D array where each row represents a profile.
    y_sample : np.ndarray
        A 2D array of the same shape as `x_sample`.

    Returns
    -------
    np.ndarray
        Absolute values of cosine similarity scores.
    """
    return np.abs(pairwise_cosine(x_sample, y_sample))


def pairwise_euclidean(x_sample: np.ndarray, y_sample: np.ndarray) -> np.ndarray:
    """
    Compute the inverse Euclidean distance for paired rows of two matrices.

    Parameters
    ----------
    x_sample : np.ndarray
        A 2D array where each row represents a profile.
    y_sample : np.ndarray
        A 2D array of the same shape as `x_sample`.

    Returns
    -------
    np.ndarray
        A 1D array of inverse Euclidean distance scores (scaled to range 0-1).
    """
    # Compute Euclidean distance and scale to a range of 0 to 1
    e_dist = np.sqrt(np.sum((x_sample - y_sample) ** 2, axis=1))
    return 1 / (1 + e_dist)


def pairwise_manhattan(x_sample: np.ndarray, y_sample: np.ndarray) -> np.ndarray:
    """Compute the inverse Manhattan distance for paired rows of two matrices.

    Parameters
    ----------
    x_sample : np.ndarray
        A 2D array where each row represents a profile.
    y_sample : np.ndarray
        A 2D array of the same shape as `x_sample`.

    Returns
    -------
    np.ndarray
        A 1D array of inverse Manhattan distance scores (scaled to range 0-1).
    """
    m_dist = np.sum(np.abs(x_sample - y_sample), axis=1)
    return 1 / (1 + m_dist)


def pairwise_chebyshev(x_sample: np.ndarray, y_sample: np.ndarray) -> np.ndarray:
    """Compute the inverse Chebyshev distance for paired rows of two matrices.

    Parameters
    ----------
    x_sample : np.ndarray
        A 2D array where each row represents a profile.
    y_sample : np.ndarray
        A 2D array of the same shape as `x_sample`.

    Returns
    -------
    np.ndarray
        A 1D array of inverse Chebyshev distance scores (scaled to range 0-1).
    """
    c_dist = np.max(np.abs(x_sample - y_sample), axis=1)
    return 1 / (1 + c_dist)


# SciPy metrics whose cdist estimates a scale (variances, covariance) from
# each batch of pairs, so a pair's similarity depends on the batch it is in.
BATCH_DEPENDENT_METRICS = ("seuclidean", "mahalanobis")
# Rows per cdist call of :func:`_cdist_diag_sim`: cdist computes the whole
# rows x rows matrix to take its diagonal.
CDIST_BLOCK = 64


def _cdist_diag_sim(
    x_sample: np.ndarray, y_sample: np.ndarray, metric: str
) -> np.ndarray:
    """Compute similarity based on the diagonal of the ScipY's cdist result (row-wise distance).

    Parameters
    ----------
    x_sample : np.ndarray
        A 2D array where each row represents a profile.
    y_sample : np.ndarray
        A 2D array of the same shape as `x_sample`.
    metric : str
        The name of the distance metric to use.

    Returns
    -------
    np.ndarray
        A 1D array of distance scores for each row pair in `x_sample` and `y_sample (diagonal).
    """
    bounded_0_1 = ["jaccard", "hamming"]
    if metric in BATCH_DEPENDENT_METRICS:  # the scale comes from the whole batch
        distance = np.diag(cdist(x_sample, y_sample, metric=metric))
    else:  # each pair's distance alone, in blocks that bound cdist's matrix
        distance = np.zeros(len(x_sample))
        for i in range(0, len(x_sample), CDIST_BLOCK):
            rows = slice(i, i + CDIST_BLOCK)
            distance[rows] = np.diag(cdist(x_sample[rows], y_sample[rows], metric))
    if metric in bounded_0_1:
        return 1 - distance
    return 1 / (1 + distance)


def get_similarity_fn(
    distance: Union[str, Callable],
    progress_bar: bool = True,
    *,
    max_workers: int | None = None,
) -> Callable:
    """Retrieve a similarity function based on a distance string identifier or custom callable.

    This function provides flexibility in specifying the distance function to be used
    for pairwise similarity computations. Users can choose a metrics from a predefined set,
    scipy.spational.distance submodule, or provide a custom callable.

    Parameters
    ----------
    distance : str or callable
        The name of the distance function or a custom callable function. Supported
        string identifiers for predefined metrics are:
        - "cosine": Cosine similarity.
        - "abs_cosine": Absolute cosine similarity.
        - "correlation": Pearson correlation coefficient.
        - "euclidean": Inverse Euclidean distance (scaled to range 0-1).
        - "manhattan": Inverse Manhattan distance (scaled to range 0-1).
        - "chebyshev": Inverse Chebyshev distance (scaled to range 0-1).

        Additionally, any distance metric supported by `scipy.spatial.distance.cdist`
        can be used by providing the metric name as a string.

        If a callable is provided, it must accept the paramters associated with each
        callable function.
    max_workers : int, optional
        NumPy pool size cap; see :func:`parallel_map`.
    progress_bar : bool
        Whether or not to show tqdm's progress bar.

    Returns
    -------
    callable
        A function implementing the specified similarity function.

    Raises
    ------
    ValueError:
        If the provided `distance` is not a recognized string identifier or a valid callable.

    Example:
    -------
    >>> distance_fn = get_distance_fn("cosine")
    >>> similarity_scores = distance_fn(x_sample, y_sample)
    """
    # Wrap the distance function for efficient batch processing
    return batch_processing(
        pairwise_similarity_fn(distance),
        progress_bar=progress_bar,
        max_workers=max_workers,
    )


def pairwise_similarity_fn(distance: Union[str, Callable]) -> Callable:
    """Return the ``(x_sample, y_sample) -> similarities`` function of ``distance``.

    The unbatched function :func:`get_similarity_fn` wraps; ``distance`` is
    as there.
    """
    # Dictionary of supported similarity functions
    similarity_functions = {
        "abs_cosine": pairwise_abs_cosine,
        "cosine": pairwise_cosine,
        "correlation": pairwise_corr,
        "euclidean": pairwise_euclidean,
        "manhattan": pairwise_manhattan,
        "chebyshev": pairwise_chebyshev,
    }

    # If a string is provided, look up the corresponding function
    if isinstance(distance, str):
        if distance in similarity_functions:
            similarity_fn = similarity_functions[distance]
        elif distance in SCIPY_METRICS_NAMES:
            similarity_fn = lambda x_sample, y_sample: _cdist_diag_sim(
                x_sample, y_sample, distance
            )
        else:
            raise ValueError(
                f"Unsupported distance function: {distance}. Supported functions are: {set(similarity_functions.keys()) | set(SCIPY_METRICS_NAMES)}"
            )
    elif callable(distance):
        # If a callable is provided, use it directly
        similarity_fn = distance
    else:
        # Raise an error if neither a string nor a callable is provided
        raise ValueError("Distance must be either a string or a callable object.")
    return similarity_fn


def random_binary_matrix(n, m, k, rng):
    """Generate a indices of k values in 1 per row in a random binary n*m matrix.

    Args:
    n: Number of rows.
    m: Number of columns.
    k: Number of 1's per row.

    Returns
    -------
    np.ndarray
        A binary matrix of shape `(n, m)` with exactly `k` ones per row.
    """
    dtype = np.uint16 if m < 2**16 else np.uint32
    indices = np.tile(np.arange(m, dtype=dtype), (n, 1))
    rng.permuted(indices, axis=1, out=indices)
    return np.sort(indices[:, :k], axis=1)


def average_precision(rel_k) -> np.ndarray:
    """Compute average precision based on binary list indices."""
    num_pos = rel_k.shape[1]
    pr_k = np.arange(1, num_pos + 1, dtype=np.float32) / (rel_k + 1)
    ap_values = pr_k.sum(axis=1) / num_pos
    return ap_values.astype(np.float32)


def ap_contiguous(
    rel_k_list: np.ndarray, counts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Average Precision (AP) scores from relevance labels.

    This function calculates Average Precision (AP) scores for each profile based on
    relevance labels and their associated counts. It also returns configurations
    indicating the number of positive and total pairs for each profile.

    Parameters
    ----------
    rel_k_list : np.ndarray
        Array of relevance labels (1 for positive pairs, 0 for negative pairs), sorted
        by descending similarity within profiles.
    counts : np.ndarray
        Array indicating how many times each profile appears in the rank list.

    Returns
    -------
    ap_scores : np.ndarray
        Array of Average Precision scores for each profile.
    null_confs : np.ndarray
        Array of configurations, where each row corresponds to:
        - Number of positive pairs (`num_pos`).
        - Total number of pairs (`counts`).
    """
    if not len(counts):
        if len(rel_k_list):
            raise ValueError("counts are empty but relevance labels were provided")
        return np.empty(0, dtype=np.float64), np.empty(
            (0, 2), dtype=np.result_type(np.uint32, np.asarray(counts).dtype)
        )

    # Convert counts into cutoff indices to segment relevance labels
    cutoffs = to_cutoffs(counts)

    num_pos = np.add.reduceat(rel_k_list, cutoffs, dtype=np.uint32)
    shift = np.empty_like(num_pos)
    shift[0], shift[1:] = 0, num_pos[:-1]

    # Calculate cumulative true positives for each profile segment
    tp = rel_k_list.cumsum() - np.repeat(shift.cumsum(), counts)

    # Rank positions for each relevance label, adjusted by cutoff indices
    k = np.arange(1, len(rel_k_list) + 1) - np.repeat(cutoffs, counts)

    # Compute precision at each rank (precision = TP / rank)
    pr_k = tp / k

    # Calculate average precision scores for each profile
    with np.errstate(divide="ignore", invalid="ignore"):
        ap_scores = np.add.reduceat(pr_k * rel_k_list, cutoffs) / num_pos

    # Generate configurations (number of positive and total pairs)
    null_confs = np.stack([num_pos, counts], axis=1)

    return ap_scores, null_confs


def get_null_dists(
    confs: np.ndarray,
    null_size: int,
    seed: int | None,
    *,
    progress_bar: bool = True,
    backend: str = "auto",
) -> np.ndarray:
    """Generate null distributions for each configuration of positive and total pairs.

    Each null is sampled exactly with :func:`copairs.nulls.ap_nulls`: sample
    ``j`` of a ``(num_pos, total)`` configuration depends only on
    ``(seed, num_pos, total, j)``, so it does not depend on the other
    configurations. The sampler materializes the output array and uses no
    disk cache.

    Parameters
    ----------
    confs : np.ndarray
        ``(n, 2)`` array where each row contains the number of positive pairs
        (`num_pos`) and total pairs (`total`) for a specific configuration.
    null_size : int
        Number of samples to generate in the null distribution.
    seed : int or None
        Random seed for reproducibility, an integer in ``[0, 2**64)``. With
        ``None``, fresh entropy is resolved once for the call.
    progress_bar : bool
        Accepted for compatibility; sampling shows no progress bar.
    backend : str
        ``"auto"`` (default), ``"cuda"``, ``"numba"`` or ``"numpy"``.
        ``"auto"`` selects Numba when usable, otherwise NumPy. Both produce
        identical draws. Choose ``"cuda"`` to sample on a GPU.

    Returns
    -------
    np.ndarray
        A 2D float32 array where each row corresponds to a null distribution for
        a specific configuration. Configurations without positives get NaN.
    """
    check_backend(backend)
    confs = _null_configurations(confs)
    null_size = check_null_size(null_size)
    seed = resolve_seed(seed)
    ranked = ~_without_positives(confs)
    if ranked.all():
        return nulls.ap_nulls(confs, null_size, seed, backend=backend)
    has_ranked = ranked.any()
    if not has_ranked:
        # No sampling call will validate the requested backend.
        resolve_backend(backend, "ap_nulls")
    out = np.full((len(confs), null_size), np.nan, dtype=np.float32)
    if has_ranked:
        out[ranked] = nulls.ap_nulls(confs[ranked], null_size, seed, backend=backend)
    return out


def _null_configurations(confs: np.ndarray) -> np.ndarray:
    """Return configuration rows, accepting a plain empty list for zero rows."""
    confs = np.asarray(confs)
    if confs.shape == (0,):
        return confs.reshape(0, 2)
    if confs.ndim != 2 or confs.shape[1] != 2:
        raise ValueError(f"confs must have shape (n, 2), got {confs.shape}")
    return confs


def _without_positives(confs: np.ndarray) -> np.ndarray:
    """Mask of the ``(n, 2)`` configurations with no positives (undefined AP).

    These configurations get NaN nulls and leave the draws of other
    configurations independent.
    """
    no_positives = confs[:, 0] == 0
    totals = confs[no_positives, 1]
    if confs.dtype.kind == "b":
        raise ValueError("configurations must be integer counts")
    if totals.size and (
        totals.dtype.kind not in "iuf"
        or not (
            np.isfinite(totals) & (totals >= 0) & (totals == np.trunc(totals))
        ).all()
    ):
        raise ValueError("each configuration needs a non-negative integer total")
    return no_positives


def p_values(
    ap_scores: np.ndarray,
    null_confs: np.ndarray,
    null_size: int,
    seed: int | None,
    progress_bar: bool = True,
    *,
    backend: str = "auto",
    max_workers: int | None = None,
):
    """Calculate p-values for an array of Average Precision (AP) scores using a null distribution.

    Null samples are those of :func:`get_null_dists`, streamed in bounded
    memory without a cache. A null score counts against an AP when it is
    ``>= score``, treating values within the scores' rounding as ties (see
    :func:`copairs.nulls.tie_thresholds`).

    Parameters
    ----------
    ap_scores : np.ndarray
        Array of observed AP scores for which to calculate p-values.
    null_confs : np.ndarray
        Configuration array indicating the relevance or context of each AP score. Used
        to generate corresponding null distributions.
    null_size : int
        Number of samples to generate in the null distribution for each configuration.
    seed : int or None
        Seed of the null samples, an integer in ``[0, 2**64)``; see
        :func:`get_null_dists`.
    progress_bar : bool
        Whether or not to show tqdm's progress bar.
    backend : str
        ``"auto"`` (default), ``"cuda"``, ``"numba"`` or ``"numpy"``, see
        :func:`get_null_dists`.
    max_workers : int, optional
        Threads of the NumPy backend (default: the CPUs this process may run
        on). Numba uses its own thread settings (``NUMBA_NUM_THREADS`` or
        ``numba.set_num_threads``). CUDA uses the GPU. P-values do not depend
        on the threads.

    Returns
    -------
    np.ndarray
        An array of p-values corresponding to the input AP scores.
        NaN AP scores and ``null_size=0`` return NaN p-values. With positive
        draws, finite scores for configurations without positives return 1.
    """
    check_backend(backend)
    null_size = check_null_size(null_size)
    scores = score_vector(ap_scores)
    null_confs = _null_configurations(null_confs)
    if len(scores) != len(null_confs):
        raise ValueError(f"{len(scores)} scores but {len(null_confs)} configurations")
    # Identify unique configurations and their indices
    confs, rev_ix = np.unique(null_confs, axis=0, return_inverse=True)
    rev_ix = rev_ix.ravel()
    ranked = ~_without_positives(confs)
    pvals = np.empty(len(rev_ix), dtype=np.float32)
    rows = ranked[rev_ix]
    pvals[~rows] = np.where(
        (null_size == 0) | np.isnan(np.asarray(scores[~rows], dtype=np.float64)),
        np.nan,
        1,
    )
    index = np.cumsum(ranked) - 1  # configuration -> row of confs[ranked]
    pvals[rows] = nulls.ap_pvalues(
        scores[rows],
        index[rev_ix[rows]],
        confs[ranked],
        null_size,
        seed,
        backend=backend,
        progress_bar=progress_bar,
        max_workers=max_workers,
    )
    return pvals


def concat_ranges(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Create a 1D array by concatenating multiple integer ranges.

    This function generates a single concatenated array from multiple ranges defined
    by the `start` and `end` arrays. Each range is inclusive of `start` and exclusive
    of `end`.

    Parameters
    ----------
    start : np.ndarray
        A 1D array of start indices for the ranges.
    end : np.ndarray
        A 1D array of end indices for the ranges. Must have the same shape as `start`.

    Returns
    -------
    np.ndarray
        A 1D array containing the concatenated ranges.
    """
    # Generate individual ranges using `range` for each pair of start and end
    slices = map(range, start, end)

    # Flatten the ranges into a single iterable
    slices = itertools.chain.from_iterable(slices)

    # Calculate the total length of the concatenated ranges
    count = (end - start).sum()

    # Create a 1D array from the concatenated ranges
    mask = np.fromiter(slices, dtype=np.int32, count=count)

    return mask


def to_cutoffs(counts: np.ndarray) -> np.ndarray:
    """Convert counts into cumulative cutoff indices.

    This function generates a 1D array of indices that mark the start of each segment
    in a cumulative list. The first index is always `0`, and subsequent indices
    correspond to the cumulative sum of counts up to the previous entry.

    Parameters
    ----------
    counts : np.ndarray
        A 1D array of counts representing the size of each segment.

    Returns
    -------
    np.ndarray
        A 1D array of cutoff indices where each value indicates the starting index
        for the corresponding segment.
    """
    # Initialize an empty array for cutoff indices
    cutoffs = np.empty_like(counts)
    if not cutoffs.size:
        return cutoffs

    # Set the first cutoff to 0 (start of the first segment)
    cutoffs[0] = 0

    # Compute subsequent cutoffs using cumulative sums, excluding the last element
    cutoffs[1:] = counts.cumsum()[:-1]

    return cutoffs
