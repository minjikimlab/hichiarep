import sys
import zlib
from contextlib import contextmanager
from math import ceil
import numpy as np
import scipy.stats as sp
from scipy.spatial.distance import jensenshannon
from scipy.sparse.linalg import expm_multiply
from scipy.sparse import diags, eye
from scipy.stats import spearmanr
from scipy.sparse.csgraph import connected_components
import time
import logging
from typing import Dict, Tuple, Union
import os
import multiprocessing as mp

try:
    from threadpoolctl import threadpool_limits
except ImportError: # Optional: should still work without this
    threadpool_limits = None

try:
    import ot # POT, only needed for compare_method="OT"
except ImportError:
    ot = None

# from .util import * # `emd` deprecated

log = logging.getLogger()
log_bin = logging.getLogger('bin')

# Keep
_worker_thread_limit = None
_warned_no_threadpoolctl = False


def _limit_blas_threads_in_worker():
    """
    Pool initializer: pin the BLAS / OpenMP thread pools of this worker to one thread

    Every forked worker inherits numpy's BLAS (OpenBLAS by default), which spawns one
    thread per CPU. With `num_cores` workers this oversubscribes the CPUs `num_cores`
    fold, and the busy-waiting BLAS threads make the dense NxN matrix powers of the
    random walk several times slower. The pool already parallelizes across windows,
    so one BLAS thread per worker is the right configuration.
    """
    global _worker_thread_limit
    if threadpool_limits is not None:
        _worker_thread_limit = threadpool_limits(limits=1)


def _make_pool(num_cores, context=mp):
    """
    A multiprocessing pool of `num_cores` workers, each with single-threaded BLAS

    Warns once if `threadpoolctl` is missing, in which case the caller should set
    OPENBLAS_NUM_THREADS=1 (and OMP_NUM_THREADS=1) in the environment instead.

    `context` is the multiprocessing context that starts the workers (default: the
    start method of the platform)
    """
    global _warned_no_threadpoolctl
    if threadpool_limits is None and not _warned_no_threadpoolctl:
        log.warning('threadpoolctl is not installed, so BLAS threads are not limited inside '
                    'the worker pool. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 before '
                    'running to avoid thread oversubscription')
        _warned_no_threadpoolctl = True
    return context.Pool(processes=num_cores, initializer=_limit_blas_threads_in_worker)


# Chromosomes of the samples of `shared_pool` (key: id of the ChromBinData), which its
# workers inherit when they are forked
_shared_chroms = None


@contextmanager
def shared_pool(samples, num_cores):
    """
    One pool of `num_cores` workers for all the window comparisons between `samples`

    The workers are forked here, after the samples are loaded, so they hold every window in
    the memory they inherit from this process (copy-on-write, nothing is copied). A task is
    then the index of a window instead of its pickled matrices, and the pool is not started
    again for every chromosome of every pair. Pass the pool to `ChromBinData.gsp_batch`

    Parameters
    ----------
    samples : iterable of GenomeBinData
        Samples that are going to be compared. They must not be modified while the pool is open
    num_cores : int
        Number of workers

    Yields
    ------
    multiprocessing.pool.Pool or None
        None if `num_cores` is 1 or if the workers cannot be forked (Windows, and macOS where
        forking is unsafe). `gsp_batch` then starts a pool per chromosome and pickles its windows
    """
    global _shared_chroms
    if num_cores <= 1 or sys.platform == 'darwin' or 'fork' not in mp.get_all_start_methods():
        yield None
        return

    _shared_chroms = {id(chrom): chrom for sample in samples for chrom in sample.chrom_dict.values()}
    try:
        with _make_pool(num_cores, context=mp.get_context('fork')) as pool:
            yield pool
    finally:
        _shared_chroms = None

PEAK_MAX_VALUE_INDEX = 3
MAX_USHRT = 65535

def emd(
    p: np.ndarray,
    q: np.ndarray
) -> Tuple[float, float]:
    """
    DEPRECATED
    Finds the Earth Mover's Distance of two 1D arrays

    Parameters
    ----------
    p : ndarray
    q : ndarray

    Returns
    -------
    tuple[float, float]
        The Earth Mover's Distance; the weight of this calculation
    """
    p_sum = p.sum()
    q_sum = q.sum()

    if p_sum == 0 and q_sum == 0:
        return 0, 0

    if p_sum == 0:
        return q.size, q_sum

    if q_sum == 0:
        return p.size, p_sum

    p = p / p_sum
    q = q / q_sum
    return c_emd(p, q, p.size), q_sum + p_sum


def jensen_shannon_divergence(
    p: np.ndarray,
    q: np.ndarray,
    base=2
) -> float:
    """
    LEGACY CODE
    Finds the jensen-shannon divergence

    Parameters
    ----------
    p : np.ndarray[np.float64]
        Graph of sample1
    q : np.ndarray[np.float64]
        Graph of sample2
    base : int, optional
        Determines base to be used in calculating scipy.entropy (Default is 2)

    Returns
    -------
    float
        Jensen-Shannon divergence
    """
    assert p.size == q.size
    p_sum = p.sum()
    q_sum = q.sum()

    if p_sum == 0 and q_sum == 0:
        return 0

    if p_sum == 0:
        return 1

    if q_sum == 0:
        return 1

    p, q = p / p_sum, q / q_sum
    # log.info(np.info(p))
    # log.info(np.info(q))
    # log.info(p[p > 0.00000001])

    m = (p + q) / 2
    return sp.entropy(p, m, base=base) / 2 + sp.entropy(q, m, base=base) / 2

def output_graph(g, n, parent_dir, chrom, sample_name, do_output=False, sparse=False):
    """
    Outputs the graphs as images for visual inspection
    """
    if not do_output:
        return
    
    if g is None and n is None:
        return

    if chrom == "chr1":
        if not sparse:
            # Only save if chromosome 1
            np.save(f'{parent_dir}/{sample_name}_{chrom}_graph.npy', g)
            np.save(f'{parent_dir}/{sample_name}_{chrom}_node_weights.npy', n)
        else:
            adjacency_matrices = np.array([mat.toarray() for mat in g])
            np.save(f'{parent_dir}/{sample_name}_{chrom}_graph.npy', adjacency_matrices)
            np.save(f'{parent_dir}/{sample_name}_{chrom}_node_weights.npy', n)


def construct_windows(
    chrom_size: int,
    window_size: int,
    window_stride: int,
    bin_size: int
):
    """
    Computes the window indices and locations for this chromosome

    Parameters
    ----------
    chrom_size : int
        The size of the chromosome
    window_size : int
        Size of sliding window
    window_stride : int
        Factor of window_size to stride (e.g. 2 means stride by window_size/2)
    bin_size : int
        Binning resolution
    
    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        window_indices : np.ndarray
            A Mx2 array where M is the number of windows
            The start and end indices of each window in bin units
        window_locations : np.ndarray
            A Mx2 array where M is the number of windows
            The start and end locations of each window in base pairs
    """
    step = window_size // window_stride

    if step == 0:
        log.error(f'Window stride factor {window_stride} too large for given window size {window_size}')
        raise ValueError(f'Window stride factor {window_stride} too large for given window size {window_size}')

    if chrom_size < window_size:
        numb_windows = 1
    else:
        numb_windows = np.floor((chrom_size - window_size) / step).astype(int) + 1

        if (chrom_size - window_size) % step != 0:
            numb_windows += 1

    window_starts = np.array([step * k for k in range(numb_windows) if step * k < chrom_size])
    window_ends = np.array([ws + window_size for ws in window_starts])
    window_ends = np.clip(window_ends, a_min=None, a_max=chrom_size)

    # Ensure that the last window is the same size as all the others by shifting it left 
    if chrom_size >= window_size:
        # Issue is only applicable if the chromosome is at least one full window long
        problematic = (window_ends - window_starts) < window_size
        if np.any(problematic):
            window_starts[problematic] = chrom_size - window_size
            window_ends[problematic] = chrom_size

            # Remove duplicates that may have been created
            window_starts, unique_indices = np.unique(window_starts, return_index=True) # Sorted (numpy v2.0.2)
            window_ends = window_ends[unique_indices]

    # Lets do a final check to ensure all windows are the correct size
    common_size = window_ends[0] - window_starts[0]
    if np.any(window_ends - window_starts != common_size):
        log.error('Error in constructing windows: Not all windows are the correct size')
        raise ValueError('Error in constructing windows: Not all windows are the correct size')

    window_locations = np.vstack((window_starts, window_ends)).T

    window_start_idx = np.floor(window_starts / bin_size).astype(int)
    # window_end_idx = np.floor(window_ends / bin_size).astype(int) + 1
    num_bins_per_window = np.ceil(common_size / bin_size).astype(int)
    window_end_idx = window_start_idx + num_bins_per_window

    window_indices = np.vstack((window_start_idx, window_end_idx)).T

    return window_indices, window_locations


def _fgw_distance_worker(args):
    C1_i, C2_i, p_i, q_i, alpha, M_single, skip_window, N, scale_cost, mass = args
    if skip_window:
        return np.nan
    
    use_partial = mass < 1.0
    
    if scale_cost == "unitless":
        # Compute W and GW for unitless scaling
        if use_partial:
            gw = ot.gromov.partial_gromov_wasserstein2(
                C1=C1_i,
                C2=C2_i,
                p=p_i,
                q=q_i,
                loss_fun="square_loss",
                symmetric=True,
                tol=1e-5,
                numItermax=300,
                m=mass,
                warn=False,
            )
            w = ot.partial.partial_wasserstein2(p_i, q_i, M_single, m=mass)
        else:
            gw = ot.gromov.gromov_wasserstein2(
                C1=C1_i,
                C2=C2_i,
                p=p_i,
                q=q_i,
                loss_fun="square_loss",
                symmetric=True,
                tol_abs=1e-5,
                tol_rel=1e-5,
                max_iter=300,
            )
            w = ot.emd2(p_i, q_i, M_single)

        scale_factor = np.sqrt(w / gw) if gw > 0 else 1.0
        C1_scaled = C1_i * scale_factor
        C2_scaled = C2_i * scale_factor
    else:
        # Interpret scale_cost as a numeric value
        C1_scaled = C1_i * scale_cost
        C2_scaled = C2_i * scale_cost

    # Compute FGW
    if use_partial:
        return ot.gromov.partial_fused_gromov_wasserstein2(
            M=M_single,
            C1=C1_scaled,
            C2=C2_scaled,
            p=p_i,
            q=q_i,
            alpha=alpha,
            loss_fun="square_loss",
            symmetric=True,
            tol=1e-5,
            numItermax=300, 
            m=mass, # only transport this amount of mass
            warn=False,
        )
    return ot.gromov.fused_gromov_wasserstein2(
        M=M_single,
        C1=C1_scaled,
        C2=C2_scaled,
        p=p_i,
        q=q_i,
        alpha=alpha,
        loss_fun="square_loss",
        symmetric=True,
        tol_abs=1e-5,
        tol_rel=1e-5,
        max_iter=300,
    )

def apply_mean_filter(A, ks=3):
    """
    Helper function for GSP methods

    Mean of the ks x ks neighborhood of every entry of A, with zeros beyond the border:
    the convolution of A with a ks x ks box of 1 / ks^2 (`mode='same'`)

    The box is separable, so the ks neighbors are summed along each row and then along each
    column. Only additions are involved: an entry whose neighborhood is all zero is exactly
    zero, and a non-negative A stays non-negative

    Parameters
    ----------
    A : np.ndarray
        Dense matrix
    ks : int
        Size of the box

    Returns
    -------
    np.ndarray
        float64 array of the shape of A
    """
    num_rows, num_cols = A.shape

    # A surrounded by the zeros that its neighborhoods reach
    padded = np.zeros((num_rows + ks - 1, num_cols + ks - 1))
    padded[ks // 2:ks // 2 + num_rows, ks // 2:ks // 2 + num_cols] = A

    row_sums = padded[:, :num_cols].copy()
    for k in range(1, ks):
        row_sums += padded[:, k:k + num_cols]

    out = row_sums[:num_rows].copy()
    for k in range(1, ks):
        out += row_sums[k:k + num_rows]

    out /= ks * ks
    return out

def pmf(x):
    """ Helper function for GSP methods """
    np.clip(x, a_min=0, a_max=None, out=x)
    x /= x.sum()
    return x

def transition_matrix(A, tol=1):
    """
    Helper function for GSP methods

    Builds the (column-stochastic) transition matrix P = A D^-1 from A.
    A node whose degree is <= `tol` is isolated: its column of P is replaced by the unit
    vector, so it keeps whatever mass it holds (an absorbing node)

    Parameters
    ----------
    A : np.ndarray
        Dense adjacency matrix
    tol : float
        Degree below which a node is considered isolated

    Returns
    -------
    P : np.ndarray
    """
    deg = np.asarray(A.sum(axis=0)).ravel()
    deg_inv = np.zeros_like(deg, dtype=float) # Changed from A.dtype to float
    nonzero = deg > tol
    deg_inv[nonzero] = 1.0 / deg[nonzero]
    P = A * deg_inv[None, :]

    # New: make the transition matrix disconnected if node is isolated
    isolated_nodes = ~nonzero
    P[:, isolated_nodes] = 0 # Only zero out the corresponding conditional PMF
    # Use np.diag_indices or explicit indexing for diagonal
    isolated_indices = np.where(isolated_nodes)[0]
    P[isolated_indices, isolated_indices] = 1.0

    return P


def random_walk(A, p, tol=1):
    """
    Helper function for GSP methods

    Returns P^p, the dense kernel of p steps of the random walk on A (see `transition_matrix`).
    The comparison itself does not form the kernel, it walks each signal step by step
    (see `walk_signal`)

    Parameters
    ----------
    A : np.ndarray
        Dense adjacency matrix
    p : int
        Power to raise the transition matrix to
    tol : float
        Degree below which a node is considered isolated

    Returns
    -------
    K : np.ndarray
        P^p
    """
    return np.linalg.matrix_power(transition_matrix(A, tol), p)


def walk_signal(P, x, p):
    """
    Helper function for GSP methods

    Walks the signal x for p steps of the random walk with transition matrix P: returns P^p x

    Computed as p matrix-vector products, which takes O(p N^2) for N nodes, instead of forming
    the kernel P^p first (`random_walk`), which takes O(N^3 log p). The two are the same up to
    the rounding of the last digits

    Parameters
    ----------
    P : np.ndarray
        Transition matrix (see `transition_matrix`)
    x : np.ndarray
        Signal to walk. Not modified
    p : int
        Number of steps

    Returns
    -------
    np.ndarray
    """
    x = x.copy()
    for _ in range(p):
        x = P @ x
    return x


def stationary_distribution(A, b, tol=1):
    """
    Helper function for GSP methods

    Closed form limit of the random walk of `random_walk` started from the PMF b, i.e.
    lim_k P^k b with P = A D^-1 built from the symmetric A.

    On each connected component C of A the walk is a reversible chain whose stationary
    distribution is proportional to the degree, and the mass that b puts on C stays on C:

        pi_i = (sum_{j in C} b_j) * deg_i / sum_{j in C} deg_j,   i in C

    No eigendecomposition or iteration is involved. The limit assumes each component is
    aperiodic, which holds as soon as one of its nodes has a self-loop (the 3x3 blur of
    `_random_walk_score` gives one to every node with a contact next to the diagonal).

    Parameters
    ----------
    A : np.ndarray
        Dense symmetric adjacency matrix, the one `random_walk` is given
    b : np.ndarray
        PMF the walk starts from
    tol : float
        Degree below which a node is isolated (as in `random_walk`)

    Returns
    -------
    np.ndarray or None
        The stationary PMF. None if A has an isolated node: such a node absorbs the mass
        of its component, so the limit is degenerate and the walk reaches it only after
        a number of steps set by the leak into the node
    """
    deg = np.asarray(A.sum(axis=0), dtype=float).ravel()
    if np.any(deg <= tol):
        return None

    n_comp, labels = connected_components(A != 0, directed=False)
    if n_comp == 1:
        return deg / deg.sum()

    mass = np.bincount(labels, weights=b, minlength=n_comp)
    deg_comp = np.bincount(labels, weights=deg, minlength=n_comp)
    return deg * (mass / deg_comp)[labels]


def total_variation(a, b):
    """
    Helper function for GSP methods

    Total variation distance 0.5 * ||a - b||_1 between the PMFs a and b, in [0, 1]:
    the largest difference in probability the two assign to any set of bins, i.e.
    the fraction of mass that has to move to turn one into the other
    """
    return 0.5 * np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)).sum()



def ot_similarity(a, b, positions=None, num_iter_max=10000000):
    """
    Helper function for GSP methods

    Earth mover's distance W (optimal transport, POT `emd2`) between the PMFs a and b,
    transformed to a similarity 1 - 2W in [-1, 1] like the jsd

    Moving mass from bin i to bin j costs |pos_i - pos_j|, their genomic distance in units of
    the window span, so W is in [0, 1]: 0 for identical PMFs, 1 if all the mass has to cross
    the whole window

    Parameters
    ----------
    a, b : np.ndarray
        PMFs over the same bins
    positions : np.ndarray, optional
        Position of each bin in the window, from 0 (first bin of the window) to 1 (last bin).
        Default: consecutive bins spanning the whole window
    num_iter_max : int
        Maximum number of iterations of the network simplex

    Returns
    -------
    float
        The similarity, np.nan if a or b is not a PMF (e.g. nan after normalizing zeros)
    """
    if ot is None:
        raise ImportError('compare_method "OT" needs the POT package: pip install POT')

    # emd2 checks that both marginals have the same mass, so renormalize in float64
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    sum_a = a.sum()
    sum_b = b.sum()
    if not (np.isfinite(sum_a) and np.isfinite(sum_b) and sum_a > 0 and sum_b > 0):
        return np.nan

    if positions is None:
        positions = np.linspace(0, 1, a.shape[0])
    cost = np.sqrt(np.abs(positions[:, None] - positions[None, :]))

    distance = ot.emd2(a / sum_a, b / sum_b, cost, numItermax=num_iter_max)
    return 1 - 2 * distance


def compare_signals(a, b, compare_method, positions=None):
    """
    Helper function for GSP methods

    positions : np.ndarray, optional
        Position of each bin in the window, from 0 to 1 (see `ot_similarity`).
        Only used by compare_method "OT"
    """
    if compare_method == "spearman":
        score, _ = spearmanr(a, b)
        return score
    elif compare_method == "pearson":
        return np.corrcoef(a, b)[0, 1]
    elif compare_method == "jsd":
        j_divergence = jensenshannon(a, b, base=2)
        # Map to [-1, 1] range and transform to similarity
        score = 2 * (1 - j_divergence) - 1 
        return score
    elif compare_method == "OT":
        return ot_similarity(a, b, positions)
    else:
        raise ValueError(f'Unknown compare method: {compare_method}')

def subsample(A1 : np.ndarray, A2 : np.ndarray, B1 : np.ndarray, B2: np.ndarray, p=1.0, seed=None):
    '''
    Subsamples adjacency matrices A1, A2 and binding intensities B1, B2

    A1, A2: Input adjacency matrices with integer elements.
    B1, B2: Input binding intensities with integer elements.
    p: After initial subsampling, further subsample to this level.
    seed: Seed of the binomial draws, anything np.random.default_rng accepts.
          Fresh entropy if None. A seeded generator per window, rather than numpy's
          global one, keeps the draws of the forked pool workers independent

    Returns: Updated A1, A2, B1, B2

    Author: Joseph Jackson
    '''
    rng = np.random.default_rng(seed)

    def subsample_pair(A : np.ndarray, B : np.ndarray):
        depthA, depthB = A.sum(), B.sum()

        if depthA == 0 or depthB == 0:
            return A, B

        if depthA > depthB:
            A = rng.binomial(A, depthB / depthA)
        else:
            B = rng.binomial(B, depthA / depthB)
        return A, B

    A1_sub, A2_sub = subsample_pair(np.rint(A1).astype(np.int64), np.rint(A2).astype(np.int64))
    B1_sub, B2_sub = subsample_pair(np.rint(B1).astype(np.int64), np.rint(B2).astype(np.int64))
    if (p < 1.0):
        A1_sub = rng.binomial(A1_sub, p)
        A2_sub = rng.binomial(A2_sub, p)
        B1_sub = rng.binomial(B1_sub, p)
        B2_sub = rng.binomial(B2_sub, p)

    # Preserve data types
    A1_sub = A1_sub.astype(A1.dtype)
    A2_sub = A2_sub.astype(A2.dtype)
    B1_sub = B1_sub.astype(B1.dtype)
    B2_sub = B2_sub.astype(B2.dtype)

    return A1_sub, A2_sub, B1_sub, B2_sub


def dead_bins(A, tol=0.0):
    """
    Helper function for GSP methods

    Boolean mask of the bins whose column of the (unblurred) coverage weighted A sums to <= tol

    A is symmetric, so this is also the row-sum test. Evaluated on the weighted matrix because
    that is what the random walk sees: with 'mult_power' weighting a bin without binding has a
    zero row even if it has raw contacts, and it is dead for the walk either way.
    A can be dense or sparse
    """
    return np.asarray(A.sum(axis=0)).ravel() <= tol


def live_mask(A1, A2, live_bin_rule='either', tol=0.0):
    """
    Helper function for GSP methods

    Bins kept for the comparison of one window pair (True = kept)

    A dead bin is an absorbing node of the walk and ends up as a near-zero entry of the
    diffused PMF. A block of such bins shared by both sides is a set of concordant bottom ranks
    that inflates the Spearman score of unrelated samples; a block present on only one side is a
    set of maximally discordant ranks that collapses the score of replicates.

    live_bin_rule : str
        'either': drop bins dead on either side (keep the intersection of the live bins)
        'both'  : drop bins dead on both sides only (keep the union of the live bins)
        'none'  : keep every bin
    """
    d1 = dead_bins(A1, tol)
    d2 = dead_bins(A2, tol)
    if live_bin_rule == 'none':
        return np.ones(d1.shape, dtype=bool)
    if live_bin_rule == 'either':
        return ~(d1 | d2)
    if live_bin_rule == 'both':
        return ~(d1 & d2)
    raise ValueError(f'Unknown live bin rule: {live_bin_rule}')


def _random_walk_gsp_worker(args):
    """
    Computes random walk GSP

    Returns
    -------
    score : float
        The comparison value for this window
    stationary_dist : np.ndarray
        Length 2 array holding, for each of the two graphs, the total variation distance
        between the walked PMF P^p x and the stationary distribution of the walk
        (see `stationary_distribution`). An entry is np.nan if the graph has an isolated
        node, if the window was skipped, if p == 0, or if `report_stationary_dist` is False
    n_live : int
        Number of bins kept by the live bin mask (see `live_mask`), returned
        with every early exit too. The window weight is n_live / N
    W_S, W_B : float
        Scores of the structure only (binding affinity replaced by ones) and the
        binding only (structure replaced by the identity) variants of the window pair,
        on the same live bins as `score`. np.nan unless `shapley_graphs` is given
    """
    A1, x1, A2, x2, p, compare_method, cross, ssp, ssp_seed, report_stationary_dist, live_bin_rule, min_live_bins, shapley_graphs = args

    if ssp is not None:
        A1 = A1.toarray()
        A2 = A2.toarray()
        A1, A2, x1, x2 = subsample(A1, A2, x1, x2, p=ssp, seed=ssp_seed)

    # Windows are no longer skipped for sparse binding affinity, dead bins are removed below instead
    N = x1.shape[0]
    # node_sparse_1 = (np.sum(x1 < 1) / N) > 0.5
    # node_sparse_2 = (np.sum(x2 < 1) / N) > 0.5
    # skip_window = node_sparse_1 | node_sparse_2

    # Live bins, from the coverage weighted A before the blur (the matrix that is walked)
    keep = live_mask(A1, A2, live_bin_rule)

    score, stationary_dist, n_live = _random_walk_score(A1, x1, A2, x2, keep, p, compare_method, cross, ssp,
                                                        report_stationary_dist, min_live_bins)
    if shapley_graphs is None:
        return score, stationary_dist, n_live, np.nan, np.nan

    # Shapley attribution: the same walk on the two ablated variants of the window pair, on the
    # live bins of the default graphs so that the three scores compare the same bins
    A1_S, A2_S, A1_B, A2_B = shapley_graphs
    ones = np.ones_like(x1)
    W_S, _, _ = _random_walk_score(A1_S, ones, A2_S, ones, keep, p, compare_method, cross, None,
                                   False, min_live_bins)
    W_B, _, _ = _random_walk_score(A1_B, x1, A2_B, x2, keep, p, compare_method, cross, None,
                                   False, min_live_bins)
    # Replace `p` with 0 to remove the blurring operation on the identity matrix
    return score, stationary_dist, n_live, W_S, W_B


def _random_walk_score(A1, x1, A2, x2, keep, p, compare_method, cross, ssp, report_stationary_dist, min_live_bins):
    """
    Helper function for GSP methods

    Random walk score of one window pair on the bins in `keep` (see `live_mask`).
    The skip rules are evaluated on the full window, then the rows / columns of A and
    the entries of x outside `keep` are removed from both sides. The inputs are not modified

    Returns
    -------
    score, stationary_dist, n_live : see `_random_walk_gsp_worker`
    """
    # Returned alongside every early exit below
    no_dist = np.full(2, np.nan)
    n_live = int(keep.sum())

    sum_x1 = np.sum(x1)
    sum_x2 = np.sum(x2)
    max_A1 = np.max(A1)
    max_A2 = np.max(A2)

    both_zero = (np.isclose(sum_x1, 0) and np.isclose(sum_x2, 0)) or (np.isclose(max_A1, 0) and np.isclose(max_A2, 0))
    one_zero = (np.isclose(sum_x1, 0) or np.isclose(sum_x2, 0)) or (np.isclose(max_A1, 0) or np.isclose(max_A2, 0))
    if both_zero:
        return np.nan, no_dist, n_live
    if one_zero:
        if compare_method in ("spearman", "pearson", "OT"):
            return 0.0, no_dist, n_live
        elif compare_method == "jsd":
            return 1.0, no_dist, n_live

    # Skip window MUST be here because there are some more special cases
    # that the `skip_window` check did not consider first
    # if skip_window:
    #     return np.nan, no_dist

    # Windows with too few live bins are skipped
    if n_live < min_live_bins:
        return np.nan, no_dist, n_live

    # Only make into dense if necessary
    if ssp is None:
        A1 = A1.toarray()
        A2 = A2.toarray()

    # Live bins: drop the dead rows / columns and signal entries from both sides
    A1 = np.ascontiguousarray(A1[np.ix_(keep, keep)])
    A2 = np.ascontiguousarray(A2[np.ix_(keep, keep)])
    x1 = x1[keep]
    x2 = x2[keep]
    # Position of each live bin in the window, from 0 (first bin) to 1 (last bin), for the OT cost
    positions = np.flatnonzero(keep) / max(keep.size - 1, 1)

    # Blur
    np.clip(apply_mean_filter(A1, ks=3), 0, None, out=A1)
    np.clip(apply_mean_filter(A2, ks=3), 0, None, out=A2)

    # Need to add self-loops for random walk
    # I = np.eye(A1.shape[0], dtype=A1.dtype)
    # A1 += I
    # A2 += I

    # Preprocess input signals to be PMFs
    x1 = pmf(x1)
    x2 = pmf(x2)

    p = int(p)

    P1 = transition_matrix(A1)
    P2 = transition_matrix(A2)

    # Forward pass i.e. P^p @ x
    x11 = walk_signal(P1, x1, p)
    x22 = walk_signal(P2, x2, p)

    # Numerical instability may not guarantee output is PMF
    x11 = pmf(x11)
    x22 = pmf(x22)

    # Distance of each walked PMF to the limit of its walk. A graph with an isolated node has
    # a degenerate limit and stays nan, so does p == 0 (no walk)
    stationary_dist = no_dist.copy()
    if report_stationary_dist and p > 0:
        for side, (A, x0, x) in enumerate(((A1, x1, x11), (A2, x2, x22))):
            pi = stationary_distribution(A, x0)
            if pi is not None:
                stationary_dist[side] = total_variation(x, pi)

    if cross:
        # cross terms
        x12 = walk_signal(P2, x1, p)
        x21 = walk_signal(P1, x2, p)

        x12 = pmf(x12)
        x21 = pmf(x21)

        val_a = compare_signals(x11, x12, compare_method, positions)
        val_b = compare_signals(x22, x21, compare_method, positions)

        return 0.5 * (val_a + val_b), stationary_dist, n_live

    # Direct
    return compare_signals(x11, x22, compare_method, positions), stationary_dist, n_live


def laplacian_sparse(A, laplacian_type):
    """ 
    Helper function for GSP methods
    A is a CSR matrix (deprecated) 
    """
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    if laplacian_type == 'combinatorial':
        D = diags(deg, shape=(n, n), format='csr')
        L = D - A
        return 0.5 * (L + L.T)  # Ensure symmetry
    elif laplacian_type == "random_walk":
        # I - A D^-1
        deg_inv = np.zeros_like(deg, dtype=A.dtype)
        nonzero = deg > 0
        deg_inv[nonzero] = 1.0 / deg[nonzero]
        D_inv = diags(deg_inv, shape=(n, n), format='csr')
        P = A @ D_inv # A D^{-1} make column stochastic
        I = eye(n, dtype=A.dtype, format='csr')
        return I - P
    
    elif laplacian_type == "symmetric_normalized":
        deg_inv_sqrt = np.zeros_like(deg, dtype=A.dtype)
        nonzero = deg > 0
        deg_inv_sqrt[nonzero] = 1.0 / np.sqrt(deg[nonzero])
        D_inv_sqrt = diags(deg_inv_sqrt, 0, shape=(n, n), format='csr')
        I = eye(n, dtype=A.dtype, format='csr')
        L = I - (D_inv_sqrt @ A @ D_inv_sqrt)
        return 0.5 * (L + L.T)  # ensure symmetry, stays sparse

    raise ValueError(f'Unknown laplacian type: {laplacian_type}')


def laplacian(A, laplacian_type, tol=1):
    """ 
    Helper function for GSP methods
    A is a dense matrix 
    """
    n = A.shape[0]
    deg = A.sum(axis=1) # will be a (n,) array
    if laplacian_type == 'combinatorial':
        D = np.diag(deg)
        L = D - A
        return 0.5 * (L + L.T)  # Ensure symmetry
    elif laplacian_type == "random_walk":
        # I - A D^-1
        deg_inv = np.zeros_like(deg, dtype=A.dtype)
        nonzero = deg > tol
        deg_inv[nonzero] = 1.0 / deg[nonzero]
        P = A * deg_inv[None, :] # column stochastic (right mat mul)
        return np.eye(n, dtype=A.dtype) - P
    
    elif laplacian_type == "symmetric_normalized":
        deg_inv_sqrt = np.zeros_like(deg, dtype=A.dtype)
        nonzero = deg > tol
        deg_inv_sqrt[nonzero] = 1.0 / np.sqrt(deg[nonzero])
        S = (deg_inv_sqrt[:, None] * A) * deg_inv_sqrt[None, :]  # D^{-1/2} A D^{-1/2}
        L = np.eye(n, dtype=A.dtype) - S

        # New: make the Laplacian disconnected where graph is disconnected
        isolated_nodes = ~nonzero
        L[isolated_nodes, :] = 0
        L[:, isolated_nodes] = 0

        return 0.5 * (L + L.T)  # Ensure symmetry
    raise ValueError(f'Unknown laplacian type: {laplacian_type}')

def construct_diffusion_kernel(L, t):
    """ Helper function for GSP methods """
    w, U = np.linalg.eigh(L)
    # Clip small negative eigenvalues to zero since L should be PSD
    np.clip(w, a_min=0, a_max=None, out=w) 
    exp_eigs = np.exp(-t * w)
    K = (U * exp_eigs) @ U.T
    return K


def _diffusion_gsp_worker(args):
    """ Computes diffusion GSP """
    A1, x1, A2, x2, t, compare_method, cross, ssp, ssp_seed = args

    if ssp is not None:
        A1 = A1.toarray()
        A2 = A2.toarray()
        A1, A2, x1, x2 = subsample(A1, A2, x1, x2, p=ssp, seed=ssp_seed)

    # Compute skip window here
    N = x1.shape[0]
    node_sparse_1 = (np.sum(x1 < 1) / N) > 0.5
    node_sparse_2 = (np.sum(x2 < 1) / N) > 0.5
    skip_window = node_sparse_1 | node_sparse_2
    
    sum_x1 = np.sum(x1)
    sum_x2 = np.sum(x2)
    max_A1 = np.max(A1)
    max_A2 = np.max(A2)

    both_zero = (np.isclose(sum_x1, 0) and np.isclose(sum_x2, 0)) or (np.isclose(max_A1, 0) and np.isclose(max_A2, 0))
    one_zero = (np.isclose(sum_x1, 0) or np.isclose(sum_x2, 0)) or (np.isclose(max_A1, 0) or np.isclose(max_A2, 0))
    if both_zero:
        return np.nan
    if one_zero:
        if compare_method in ("spearman", "pearson", "OT"):
            return 0.0
        elif compare_method == "jsd":
            return 1.0 
        
    # Skip window MUST be here because there are some more special cases
    # that the `skip_window` check did not consider first
    if skip_window:
        return np.nan
        
    # If not already dense, convert to dense for blurring
    if ssp is None:
        A1 = A1.toarray()
        A2 = A2.toarray()

    # Blur
    np.clip(apply_mean_filter(A1, ks=3), 0, None, out=A1)
    np.clip(apply_mean_filter(A2, ks=3), 0, None, out=A2)

    # Compute kernels
    L1 = laplacian(A1, laplacian_type="symmetric_normalized")
    L2 = laplacian(A2, laplacian_type="symmetric_normalized")

    # K1 = construct_diffusion_kernel(L1, t) # Takes a long time
    # K2 = construct_diffusion_kernel(L2, t) # Takes a long time

    # Preprocess input signals to be PMFs
    x1 = pmf(x1)
    x2 = pmf(x2)

    # Forward pass i.e. exp^{-tL} @ x
    x11 = expm_multiply(-t * L1, x1)  
    x22 = expm_multiply(-t * L2, x2)  
    # x11 = K1 @ x1 # Takes a long time
    # x22 = K2 @ x2 # Takes a long time

    # Numerical instability may not guarantee output is PMF
    x11 = pmf(x11)
    x22 = pmf(x22)

    if cross:
        # cross terms
        x12 = expm_multiply(-t * L2, x1)
        x21 = expm_multiply(-t * L1, x2) 
        # x12 = K2 @ x1 # Takes a long time
        # x21 = K1 @ x2 # Takes a long time

        x12 = pmf(x12)
        x21 = pmf(x21)

        val_a = compare_signals(x11, x12, compare_method)
        val_b = compare_signals(x22, x21, compare_method)

        return 0.5 * (val_a + val_b)

    # Direct 
    return compare_signals(x11, x22, compare_method)
    


def _wasserstein_worker(args):
    x1, x2, skip_window, feat, weight = args
    if skip_window:
        return np.nan
    
    n = x1.shape[0]

    if weight == "uniform":
        p = np.full(n, 1.0 / n)
        q = np.full(n, 1.0 / n)
    elif weight == "BA":
        sum_x1 = np.sum(x1)
        sum_x2 = np.sum(x2)
        p = x1 / sum_x1 if sum_x1 > 0 else np.full(n, 1.0 / n)
        q = x2 / sum_x2 if sum_x2 > 0 else np.full(n, 1.0 / n)
    else:
        p = np.full(n, 1.0 / n)
        q = np.full(n, 1.0 / n)


    def compute_normalize_features(features):
        mean_ = np.mean(features, axis=0, keepdims=True)
        mean_[mean_ == 0] = 1.0
        return features / mean_

    # Feature construction
    if feat == "index":
        # assume weight is BA 
        return c_emd(p.astype(np.float64), q.astype(np.float64), n)
    elif feat == "BA":
        X1 = x1.reshape(-1, 1).astype(np.float32)
        X2 = x2.reshape(-1, 1).astype(np.float32)
    elif feat == "index_BA":
        X1 = np.vstack((np.arange(n), x1)).T.astype(np.float32)
        X2 = np.vstack((np.arange(n), x2)).T.astype(np.float32)

    # Mean normalize
    X1 = compute_normalize_features(X1)
    X2 = compute_normalize_features(X2)

    M = ot.dist(X1, X2, metric="euclidean")

    return ot.emd2(p, q, M)


def _jsd_worker(args):
    g1, g2 = args

    max_graph = np.max(g1)
    max_o_graph = np.max(g2)

    if max_graph == 0 and max_o_graph == 0:
        return 0.0

    if max_graph == 0 or max_o_graph == 0:
        return -1.0

    # Blur
    np.clip(apply_mean_filter(g1, ks=3), 0, None, out=g1)
    np.clip(apply_mean_filter(g2, ks=3), 0, None, out=g2)

    graph_flat = g1.flatten()
    o_graph_flat = g2.flatten()
    j_divergence = jensen_shannon_divergence(graph_flat, o_graph_flat)

    # Make j_value range from -1 to 1
    j_value = 2 * (1 - j_divergence) - 1

    return j_value

def _emd_worker(args):
    g1, g2 = args

    max_graph = np.max(g1)
    max_o_graph = np.max(g2)

    if max_graph == 0 and max_o_graph == 0:
        return 0.0

    if max_graph == 0 or max_o_graph == 0:
        return -1.0

    # Blur
    np.clip(apply_mean_filter(g1, ks=3), 0, None, out=g1)
    np.clip(apply_mean_filter(g2, ks=3), 0, None, out=g2)
    
    # Calculate emd for all rows and columns -> Take weighted average
    emd_distance_list = []
    emd_weight_list = []
    for k in range(g1.shape[0]):
        emd_dist, emd_weight = emd(g1[k], g2[k])
        emd_distance_list.append(emd_dist)
        emd_weight_list.append(emd_weight)

        emd_dist, emd_weight = emd(g1[:, k], g2[:, k])
        emd_distance_list.append(emd_dist)
        emd_weight_list.append(emd_weight)

    max_emd_weight = np.max(emd_weight_list)

    if max_emd_weight == 0:
        overall_emd_dist = 0.0
    else:
        overall_emd_dist = np.average(emd_distance_list, weights=emd_weight_list)

    # Transformation
    max_emd_dist = g1.shape[0] - 1
    numerator = overall_emd_dist - max_emd_dist
    emd_value = 2 * numerator * numerator / (
            max_emd_dist * max_emd_dist) - 1
    
    return emd_value


    

def gsp_task(chrom, o_chrom, i, kernel_type, mu, compare_method, cross, ssp, pair_seed,
             report_stationary_dist, live_bin_rule, min_live_bins, shapley):
    """
    Arguments of `_random_walk_gsp_worker` (or `_diffusion_gsp_worker`) for window i of the
    chromosomes `chrom` and `o_chrom` (ChromBinData). See `ChromBinData.gsp_batch`
    """
    task = (chrom.adjacency_matrices[i], chrom.node_weights[i].copy(),
            o_chrom.adjacency_matrices[i], o_chrom.node_weights[i].copy(),
            mu, compare_method, cross, ssp, (pair_seed, i))

    if kernel_type == "diffusion":
        # The diffusion worker takes the task without the reporting flag, the live bin and the Shapley arguments
        return task

    # Structure only and binding only graphs of both samples, for the Shapley attribution
    shapley_graphs = None
    if shapley:
        shapley_graphs = (chrom.adjacency_matrices_S[i], o_chrom.adjacency_matrices_S[i],
                          chrom.adjacency_matrices_B[i], o_chrom.adjacency_matrices_B[i])

    return task + (report_stationary_dist, live_bin_rule, min_live_bins, shapley_graphs)


def _shared_gsp_worker(args):
    """
    Worker of `shared_pool`: scores window i of two chromosomes that the worker inherited

    args is (key of chrom, key of o_chrom, i, kernel_type, ...) with the keys of `_shared_chroms`
    and the remaining arguments of `gsp_task`
    """
    key, o_key, i, kernel_type = args[:4]
    task = gsp_task(_shared_chroms[key], _shared_chroms[o_key], *args[2:])

    if kernel_type == "diffusion":
        return _diffusion_gsp_worker(task)
    return _random_walk_gsp_worker(task)


class ChromBinData:
    """
    A class used to represent a chromosome in a sample

    The difference with `ChromLoopData` class is that this class is a binned representation
    of loops, as opposed to loop-level granularity

    Attributes
    ----------
    name : str
        The name of the chromosome
    size : int
        The size of the chromosome
    sample_name : str
        The name of the sample this chromosome belongs to
    bin_size : int
        The size of each bin i.e. resolution
    
    window_indices : np.ndarray
        The start and end indices of each window in bin units
    window_locations : np.ndarray
        The start and end locations of each window in base pairs.
        A single window if the chromosome was loaded for a genomic region
    adjacency_matrices : list
        A list of NxN COO sparse adjacency matrices for each window.
        N is the number of bins per window.
    node_weights : np.ndarray
        A MxN array of binding affinity for the chromosome
        M is the number of windows
        N is the number of bins per window
    adjacency_matrices_S, adjacency_matrices_B : list
        Coverage weighted adjacency matrices of the structure only (binding affinity
        replaced by ones) and binding only (structure replaced by the identity) variants
        of each window, for the Shapley attribution. None unless loaded with shapley=True
    alignment : np.ndarray
        A (M,) array of the alignment score of each window: the Pearson correlation between its
        binding affinity and the marginal of its contacts with the whole chromosome
        (see `genome_bin_data.alignment_score`). None unless loaded with alignment=True
    """

    def __init__(
            self,
            chrom_name: str,
            chrom_size: int,
            sample_name: str,
            bin_size: int,
            window_size: int,
            window_stride: int,
            region: Tuple[int, int] = None
    ):
        # Parameters
        self.name = chrom_name
        self.size = chrom_size
        self.sample_name = sample_name
        self.bin_size = bin_size

        # Data Attributes
        if region is None:
            self.window_indices, self.window_locations = construct_windows(chrom_size, window_size, window_stride, bin_size)
        else:
            # A single window over the bin aligned region (start, end) instead of the sliding windows
            self.window_locations = np.array([region])
            self.window_indices = self.window_locations // bin_size
        self.adjacency_matrices = None # Populated later on
        self.node_weights = None # Populated later on
        self.adjacency_matrices_S = None # Populated later on (shapley=True only)
        self.adjacency_matrices_B = None # Populated later on (shapley=True only)
        self.alignment = None # Populated later on (alignment=True only)

    def finish_init(self):
        """
        Finalize the initialization of this chromosome data
        Checks the sizes of each attributes. Specifically that 

            - self.adjacency_matrices is a list of M sparse COO matrices that are (N, N) 
            - self.node_weights is shape (M, N)
        
        where M is the number of windows and N is the number of bins per window
        """
        num_windows = self.window_indices.shape[0]
        num_bins_per_window = self.window_indices[0, 1] - self.window_indices[0, 0]

        if self.adjacency_matrices is not None:
            if len(self.adjacency_matrices) != num_windows:
                log.error(f'Adjacency matrices length mismatch for {self.sample_name} {self.name}: '
                          f'expected {num_windows}, got {len(self.adjacency_matrices)}')
                raise ValueError(f'Adjacency matrices length mismatch for {self.sample_name} {self.name}: '
                                 f'expected {num_windows}, got {len(self.adjacency_matrices)}')

            for i, mat in enumerate(self.adjacency_matrices):
                if mat.shape != (num_bins_per_window, num_bins_per_window):
                    log.error(f'Adjacency matrix shape mismatch for {self.sample_name} {self.name} window {i}: '
                              f'expected ({num_bins_per_window}, {num_bins_per_window}), '
                              f'got {mat.shape}')
                    raise ValueError(f'Adjacency matrix shape mismatch for {self.sample_name} {self.name} window {i}: '
                                     f'expected ({num_bins_per_window}, {num_bins_per_window}), '
                                     f'got {mat.shape}')

        if self.node_weights is not None:
            if self.node_weights.shape != (num_windows, num_bins_per_window):
                log.error(f'Node weights shape mismatch for {self.sample_name} {self.name}: '
                          f'expected ({num_windows}, {num_bins_per_window}), '
                          f'got {self.node_weights.shape}')
                raise ValueError(f'Node weights shape mismatch for {self.sample_name} {self.name}: '
                                 f'expected ({num_windows}, {num_bins_per_window}), '
                                 f'got {self.node_weights.shape}')
            

    def filter_with_peaks(
        self,
        peak_array: np.ndarray,
        both_peak_support: bool = False
    ) -> bool:
        """
        Filters out Hi-C contacts without peak support using matrix operations

        Parameters
        ----------
        peak_array : np.ndarray
            1D array of peak values (dense)
        both_peak_support : bool, optional
            Whether to only keep loops that have peak support on both sides
            (default is False)

        Returns
        -------
        bool
            Whether the chromosome had any problems when filtering
        """
        start_time = time.time()
        
        # Count non-zero peaks for logging
        nnz = np.count_nonzero(peak_array)
        log.info(f"Filtering {self.sample_name} {self.name} with {nnz}/{len(peak_array)} number of non-zero bins (approx no. peaks)...")

        total_before = 0
        total_after = 0
        # Iterate over windows and apply filter
        for i, adj_mat in enumerate(self.adjacency_matrices):
            # Get window bounds
            window_start_idx = self.window_indices[i, 0]
            window_end_idx = self.window_indices[i, 1]
            
            # Extract peaks for this window
            # Ensure we don't go out of bounds of peak_array
            p_window = peak_array[window_start_idx:window_end_idx]
            
            # Create binary mask (1 if peak, 0 if not)
            mask = (p_window > 0).astype(np.float32)
            # Float32 aligns with the adjacency matrix datatype
            
            # Create diagonal matrix
            D = diags(mask)
            
            if both_peak_support:
                # Keep interaction if BOTH anchors are peaks
                # A_new = D * A * D
                self.adjacency_matrices[i] = D @ adj_mat @ D
            else:
                # Keep interaction if AT LEAST ONE anchor is a peak
                # Equivalent to removing interactions where NEITHER is a peak
                # A_removed = (I-D) * A * (I-D)
                # A_new = A - A_removed
                
                inv_mask = 1.0 - mask
                D_inv = diags(inv_mask)
                
                # Calculate what to remove (interactions between two non-peaks)
                to_remove = D_inv @ adj_mat @ D_inv
                
                # Subtract from original
                self.adjacency_matrices[i] = adj_mat - to_remove
            
            # Clean up zeros to maintain sparsity
            self.adjacency_matrices[i].eliminate_zeros()

            total_before += adj_mat.data.sum()
            total_after += self.adjacency_matrices[i].data.sum()

        # Check if we have any loops left
        log.info(f"Genome-wide sum of adjacency matrix weights:"
                 f"  Before peak support filter: {total_before}"
                 f"  After peak support filter: {total_after}"
                 )

        if total_after == 0:
            log.warning(f"No loops left. Skipping")
            return False

        log.debug(f'Time taken: {time.time() - start_time}\n')
        return True




    def fgw_distance_batch(self, g1, g2, x1, x2, alpha, cost, gvmax=100.0,
                           scale_cost='unitless', mass=1.0, num_cores=1):
        """
        DEPRECATED

        Computes the FGW on batches of attributed graphs
        Specifically, we batch across the first dimension (M):

            - g1: MxNxN
            - x1: MxN

        Returns a list of FGW distances for each pair in the batch and the window weights
        """
        # Ensure non-negative values first
        g1 = np.maximum(g1, 0)
        g2 = np.maximum(g2, 0)
        
        # Compute per-window max from the current arrays
        max_graph = np.max(g1, axis=(1, 2))
        o_max_graph = np.max(g2, axis=(1, 2))

        # Compute window weights
        global_max_graph = np.max(max_graph)
        global_max_o_graph = np.max(o_max_graph)
        
        denom_g1 = global_max_graph if global_max_graph > 0 else 1.0
        denom_g2 = global_max_o_graph if global_max_o_graph > 0 else 1.0
        window_weights = max_graph / denom_g1 + o_max_graph / denom_g2

        common_max = np.maximum(max_graph, o_max_graph)

        # Condition 1: both graphs are zero matrices
        graphs_zero = (common_max == 0)

        # Condition 2: more than 80% of node feature bins are zero
        # node_sparse_1 = (np.sum(x1 == 0, axis=1) / x1.shape[1]) > 0.8
        # node_sparse_2 = (np.sum(x2 == 0, axis=1) / x2.shape[1]) > 0.8
        # node_sparse = node_sparse_1 | node_sparse_2

        # Condition 3: both graphs after percentile clipping are zero matrices
        g1_flat = g1.reshape(g1.shape[0], -1)
        g2_flat = g2.reshape(g2.shape[0], -1)
        g1_vmax = np.percentile(g1_flat, gvmax, axis=1)
        g2_vmax = np.percentile(g2_flat, gvmax, axis=1)
        graphs_percentile_zero = (g1_vmax == 0) & (g2_vmax == 0)

        # skip_window = graphs_zero | node_sparse | graphs_percentile_zero
        skip_window = graphs_zero | graphs_percentile_zero # Remove condition 2

        # Create cost matrices using the already-computed max values
        if cost == "linear_pairs":
            denom = np.where(common_max > 0, common_max, 1.0)[:, None, None]
            C1 = 1.0 - (g1 / denom)
            C2 = 1.0 - (g2 / denom)
        elif cost == "linear":
            denom1 = np.where(max_graph > 0, max_graph, 1.0)[:, None, None]
            denom2 = np.where(o_max_graph > 0, o_max_graph, 1.0)[:, None, None]
            C1 = 1.0 - (g1 / denom1)
            C2 = 1.0 - (g2 / denom2)
        elif cost == "adjacency":
            denom1 = np.where(max_graph > 0, max_graph, 1.0)[:, None, None]
            denom2 = np.where(o_max_graph > 0, o_max_graph, 1.0)[:, None, None]
            C1 = g1 / denom1
            C2 = g2 / denom2
        else:
            log.error(f'Unknown cost function: {cost}')
            raise ValueError(f'Unknown cost function: {cost}')

        # Use node features as weights (PMF)
        x1_sum = x1.sum(axis=1, keepdims=True)
        x2_sum = x2.sum(axis=1, keepdims=True)

        # Handle cases where sum is 0 to avoid division by zero and create uniform distribution
        p = np.divide(x1, x1_sum, where=x1_sum > 0, out=np.full_like(x1, 1.0 / x1.shape[1]))
        q = np.divide(x2, x2_sum, where=x2_sum > 0, out=np.full_like(x2, 1.0 / x2.shape[1]))

        # Create linear distance decay feature matrix
        num_bins = g1.shape[1]
        coords = np.arange(num_bins).reshape(-1, 1)

        # The feature cost matrix M is the same for all items in the batch
        M_single = ot.dist(coords, coords, metric='euclidean')
        M_single = M_single.astype(np.float32) / np.max(M_single) 

        # Turns out to be slower on CPU for batch processing
        # res = ot.batch.solve_gromov_batch(
        #     C1=C1,
        #     C2=C2,
        #     a=p,
        #     b=q,
        #     M=M_single[None, :, :],
        #     alpha=alpha,
        #     loss="sqeuclidean",
        #     symmetric=True,
        # )
        # distances = res.value

        M = g1.shape[0]
        N = g1.shape[1]
        if num_cores > 1:
            # Multi-core processing
            tasks = [
                (C1[i], C2[i], p[i], q[i], alpha, M_single, skip_window[i], N, scale_cost, mass)
                for i in range(M)
            ]
            with _make_pool(num_cores) as pool:
                distances = np.array(pool.map(_fgw_distance_worker, tasks))
        else:
            # Fallback to single core 
            use_partial = mass < 1.0

            distances = []
            for i in range(M):
                if skip_window[i]:
                    distances.append(np.nan)
                else:
                    # Scale cost matrices
                    if scale_cost == "unitless":
                        # Compute W and GW for unitless scaling
                        if use_partial:
                            gw = ot.gromov.partial_gromov_wasserstein2(
                                C1=C1[i],
                                C2=C2[i],
                                p=p[i],
                                q=q[i],
                                loss_fun="square_loss",
                                symmetric=True,
                                tol=1e-5,
                                numItermax=300,
                                m=mass,
                                warn=False,
                            )
                            w = ot.partial.partial_wasserstein2(p[i], q[i], M_single, m=mass)
                        else:
                            gw = ot.gromov.gromov_wasserstein2(
                                C1=C1[i],
                                C2=C2[i],
                                p=p[i],
                                q=q[i],
                                loss_fun="square_loss",
                                symmetric=True,
                                tol_abs=1e-5,
                                tol_rel=1e-5,
                                max_iter=300,
                            )
                            w = ot.emd2(p[i], q[i], M_single)
                        
                        scale_factor = np.sqrt(w / gw) if gw > 0 else 1.0
                        C1_scaled = C1[i] * scale_factor
                        C2_scaled = C2[i] * scale_factor
                    else:
                        # Interpret scale_cost as a numeric value
                        C1_scaled = C1[i] * scale_cost
                        C2_scaled = C2[i] * scale_cost
                    
                    # Compute FGW
                    if use_partial:
                        dist = ot.gromov.partial_fused_gromov_wasserstein2(
                            M=M_single,
                            C1=C1_scaled,
                            C2=C2_scaled,
                            p=p[i],
                            q=q[i],
                            alpha=alpha,
                            loss_fun="square_loss",
                            symmetric=True,
                            tol=1e-5,
                            numItermax=300,
                            m=mass,
                            warn=False,
                        )
                    else:
                        dist = ot.gromov.fused_gromov_wasserstein2(
                            M=M_single,
                            C1=C1_scaled,
                            C2=C2_scaled,
                            p=p[i],
                            q=q[i],
                            alpha=alpha,
                            loss_fun="square_loss",
                            symmetric=True,
                            tol_abs=1e-5,
                            tol_rel=1e-5,
                            max_iter=300,
                        )
                    distances.append(dist)
            distances = np.array(distances)

        return distances, window_weights
    

    def gsp_batch(self, o_chrom, kernel_type, mu, compare_method, cross, ssp, num_cores=1,
                  report_stationary_dist=False, live_bin_rule='either', min_live_bins=10, shapley=False,
                  pool=None):
        """
        Computes the GSP distances on batches of graphs.
        Uses sparse matrices directly for efficiency with expm_multiply.
        
        Parameters
        ----------
        o_chrom : ChromBinData
            The other chromosome to compare against
        kernel_type : str
            Type of graph kernel to use: either "diffusion" or "random_walk"
        mu : float or int
            Diffusion time parameter
            OR 
            Power for random walk
        compare_method : str
            Method to compare diffusion states ("spearman", "pearson", "jsd" or "OT")
        cross : bool
            Whether to use cross comparison
        ssp : float
            Subsample percentage in [0, 1]. If None, then no subsampling is done.
            If specified as a float between 0 and 1, then that initial subsampling is done
            to ensure the read depth is identical between any two pairs.
            Additional subsampling is done that is a proportion of this common read depth.
            Window i is subsampled with the seed (crc32 of the sample and chromosome names, i)
        num_cores : int
            Number of cores to use
        report_stationary_dist : bool
            Whether to also report, for each window and each sample, the total variation
            distance between the walked PMF and the stationary distribution of the walk
            (see `stationary_distribution`). Only applies to kernel_type == "random_walk"
        live_bin_rule : str
            Which dead bins to drop from a window pair before the random walk:
            'either', 'both' or 'none' (see `live_mask`).
            Only applies to kernel_type == "random_walk"
        min_live_bins : int
            Windows with fewer live bins are skipped (nan).
            Only applies to kernel_type == "random_walk"
        shapley : bool
            Whether to also score the structure only and binding only variants of every
            window pair (`adjacency_matrices_S`, `adjacency_matrices_B`) for the Shapley
            attribution. Only applies to kernel_type == "random_walk"
        pool : multiprocessing.pool.Pool, optional
            Pool of `shared_pool`, opened with the samples of both chromosomes. Its workers
            score the windows instead of a pool started here, and `num_cores` is ignored

        Returns
        -------
        distances : np.ndarray
            (M,) array of comparison values
        window_weights : np.ndarray
            (M,) array of window weights. For kernel_type == "random_walk" this is
            beta = n_live / N, the fraction of bins kept by the live bin mask.
            Otherwise all ones
        stationary_dist : np.ndarray
            (M, 2) array holding the distance of the random walk of each of the two
            samples to its stationary distribution. All nan if not reported/applicable
        shapley_scores : np.ndarray
            (M, 2) array holding W_S and W_B of every window. All nan if `shapley` is False
        """
        # We use the sparse matrices directly
        adj_list1 = self.adjacency_matrices
        adj_list2 = o_chrom.adjacency_matrices
        
        # Node weights are dense (M, N)
        weights1 = self.node_weights
        weights2 = o_chrom.node_weights
        
        M = len(adj_list1) # number of windows
        N = weights1.shape[1] # number of bins per window

        if kernel_type == "random_walk" and N < min_live_bins:
            log.warning(f'{self.name}: windows have {N} bins, fewer than min_live_bins={min_live_bins}, '
                        f'so every window with data on both sides is skipped (nan)')

        # BA is not yet normalized, so we deem BA to be "0" if count is less than 1
        # If more than 50% of the nodes in the window are "0", we skip the window
        # node_sparse_1 = (np.sum(weights1 < 1, axis=1) / N) > 0.5
        # node_sparse_2 = (np.sum(weights2 < 1, axis=1) / N) > 0.5
        # skip_window = node_sparse_1 | node_sparse_2

        # Structure only and binding only graphs of both samples, for the Shapley attribution
        if shapley and (self.adjacency_matrices_S is None or o_chrom.adjacency_matrices_S is None):
            log.error('The Shapley attribution needs the samples to be loaded with shapley=True')
            raise ValueError('The Shapley attribution needs the samples to be loaded with shapley=True')

        if kernel_type == "diffusion":
            worker = _diffusion_gsp_worker
        elif kernel_type == "random_walk":
            worker = _random_walk_gsp_worker
        else:
            raise ValueError(f'Unknown kernel type: {kernel_type}')

        # Subsampling seed of every window (ssp), fixed by the pair, the chromosome and the window so the
        # draws neither depend on the pool worker that scores the window nor repeat across workers
        pair_seed = zlib.crc32(f'{self.sample_name}\t{o_chrom.sample_name}\t{self.name}'.encode())

        # Arguments of `gsp_task` shared by every window
        task_args = (kernel_type, mu, compare_method, cross, ssp, pair_seed,
                     report_stationary_dist, live_bin_rule, min_live_bins, shapley)

        if pool is not None:
            # The workers of `shared_pool` already hold both chromosomes, so a task only names the window
            results = pool.map(_shared_gsp_worker, [(id(self), id(o_chrom), i) + task_args for i in range(M)])
        else:
            tasks = [gsp_task(self, o_chrom, i, *task_args) for i in range(M)]
            if num_cores > 1:
                with _make_pool(num_cores) as chrom_pool:
                    results = chrom_pool.map(worker, tasks)
            else:
                results = [worker(t) for t in tasks]

        # Only the random walk worker reports the distance to the stationary distribution
        stationary_dist = np.full((M, 2), np.nan)

        window_weights = np.ones(M)
        shapley_scores = np.full((M, 2), np.nan)

        if kernel_type == "random_walk":
            distances = np.array([r[0] for r in results])
            stationary_dist = np.array([r[1] for r in results], dtype=float).reshape(M, 2)
            # Window weight beta = n_live / N, the fraction of bins kept by the live bin mask
            window_weights = np.array([r[2] for r in results], dtype=float) / N
            # W_S, W_B (nan unless `shapley`)
            shapley_scores = np.array([r[3:5] for r in results], dtype=float).reshape(M, 2)
        else:
            distances = np.array(results)

        return distances, window_weights, stationary_dist, shapley_scores
    
    def wasserstein_batch(self, o_chrom, feat, weight, num_cores=1):
        """
        DEPRECATED 
        
        Computes the Wasserstein distance on batches of graphs.  

        Parameters
        ----------
        o_chrom : ChromBinData
            The other chromosome to compare against
        num_cores : int
            Number of cores to use
        """
        weights1 = self.node_weights
        weights2 = o_chrom.node_weights

        # Number of windows
        M = weights1.shape[0]

        tasks = [
            (weights1[i], weights2[i], False, feat, weight)
            for i in range(M)
        ]

        if num_cores > 1:
            with _make_pool(num_cores) as pool:
                distances = np.array(pool.map(_wasserstein_worker, tasks))
        else:
            distances = np.array([_wasserstein_worker(t) for t in tasks])

        window_weights = np.ones(M)

        return distances, window_weights
    
    def emd_jsd_batch(self, o_chrom, method, num_cores=1):
        """
        Computes JSD or EMD on batches of graphs using the old logic.
        """
        # Convert to dense matrices
        adj_list1 = [mat.toarray() for mat in self.adjacency_matrices]
        adj_list2 = [mat.toarray() for mat in o_chrom.adjacency_matrices]

        # Number of windows
        M = len(adj_list1)

        # Compute window weights
        max_graph = np.array([np.max(m) for m in adj_list1])
        o_max_graph = np.array([np.max(m) for m in adj_list2])
        
        global_max_graph = np.max(max_graph)
        global_max_o_graph = np.max(o_max_graph)
        
        denom_g1 = global_max_graph if global_max_graph > 0 else 1.0
        denom_g2 = global_max_o_graph if global_max_o_graph > 0 else 1.0
        window_weights = max_graph / denom_g1 + o_max_graph / denom_g2

        tasks = [
            (adj_list1[i].astype(np.float64), adj_list2[i].astype(np.float64))
            for i in range(M)
        ]

        if num_cores > 1:
            if method == "emd":
                with _make_pool(num_cores) as pool:
                    distances = np.array(pool.map(_emd_worker, tasks))
            else: 
                with _make_pool(num_cores) as pool:
                    distances = np.array(pool.map(_jsd_worker, tasks))
        else:
            if method == "emd":
                distances = np.array([_emd_worker(t) for t in tasks])
            else:
                distances = np.array([_jsd_worker(t) for t in tasks])

        return distances, window_weights


    def compare(
        self,
        o_chrom: 'ChromBinData',
        alpha: float = 0.5,
        method: str = 'random_walk',
        mu: Union[float, int] = 1.0,
        cross: bool = False,
        compare_method: str = 'spearman',
        cost : str = 'linear',
        output_dir: str = 'output',
        do_output_graph: bool = False,
        param_str: str = '',
        gvmax: float = 100.0,
        scale_cost: str = 'unitless',
        mass: float = 1.0,
        feat: str = 'index_BA',
        weight: str = 'uniform',
        ssp: float = None,
        num_cores: int = 1,
        report_stationary_dist: bool = False,
        live_bin_rule: str = 'either',
        min_live_bins: int = 10,
        shapley: bool = False,
        pool=None
    ):
        """
        Compares this chromosome with another chromosome using the specified method

        The sparse matrices are all converted to dense matrices for batch comparison.
        Specifically:

        1. Adjacency matrices: MxNxN
        2. Node weights: MxN

        where M is the number of windows and N is the number of bins per window

        Parameters
        ----------
        o_chrom : ChromBinData
            The other chromosome to compare against
        method : str
            Comparison method to use. Options are:

            - 'random_walk'
            - 'diffusion'
        mu : float or int
            Power to raise the random walk transition matrix (if method is 'random_walk')
            Diffusion time step (if method is 'diffusion')    
        cross : bool
            Whether to compare the signals 'direct' or 'cross'.
            See chia_rep.compare() documentation for details.
        compare_method : str
            Method to compare processed binding affinity signals 
            after passing through random walk or diffusion.
            One of 'spearman', 'pearson', 'jsd' or 'OT' (see `compare_signals`)
        output_dir : str
            Output folder
        do_output_graph : bool
            Whether to output the processed graphs for each window of chromosome 1
            as .npys for debugging purposes
        num_cores : int
            Number of pools to use for parallel processing across the windows of a chromosome
        pool : multiprocessing.pool.Pool, optional
            Pool of `shared_pool` to score the windows with instead of a pool started for this
            chromosome (only used by method 'random_walk' and 'diffusion', see `gsp_batch`)
        param_str : str
            Parameter string that is the subfolder name under output_dir
        ssp : float
            Subsample percentage in [0, 1]. If None, then no subsampling is done.
            If specified as a float between 0 and 1, then that initial subsampling is done
            to ensure the read depth is identical between any two pairs.
            Additional subsampling is done that is a proportion of this common read depth.
        report_stationary_dist : bool
            Whether to also report the distance of the random walk of each sample to its
            stationary distribution for each window (only applies to method == 'random_walk',
            see `gsp_batch`)
        live_bin_rule : str
            Which dead bins to drop from a window pair before the random walk:
            'either', 'both' or 'none' (only applies to method == 'random_walk')
        min_live_bins : int
            Windows with fewer live bins are skipped (only applies to method == 'random_walk')
        shapley : bool
            Whether to also compute W_S and W_B of every window for the Shapley attribution
            (only applies to method == 'random_walk', see `gsp_batch`)

        Returns
        -------
        tuple
            A tuple containing:
            - distances : np.ndarray
                Array of distances for each window
            - window_weights : np.ndarray
                Array of weights for each window. For method == 'random_walk' this is
                beta = n_live / N, the fraction of bins kept by the live bin mask
            - max_graph : np.ndarray (deprecated)
                Array of maximum graph values for each window in this chromosome
            - o_max_graph : np.ndarray (deprecated)
                Array of maximum graph values for each window in the other chromosome
            - stationary_dist : np.ndarray
                (M, 2) array holding the total variation distance of the random walk on
                this chromosome and on the other chromosome to its stationary distribution,
                for each window. All nan when not reported/applicable
            - shapley_scores : np.ndarray
                (M, 2) array holding W_S and W_B of every window.
                All nan when not computed/applicable
        """

        # Output graph variables if chr1
        comparison_name = f'{self.sample_name}_{o_chrom.sample_name}'
        parent_dir = f'{output_dir}/{param_str}/comparisons/{comparison_name}'

        if method == "fgw":

            # Convert sparse matrices to dense
            adjacency_matrices = np.array([mat.toarray() for mat in self.adjacency_matrices])
            node_weights = self.node_weights # already dense

            o_adjacency_matrices = np.array([mat.toarray() for mat in o_chrom.adjacency_matrices])
            o_node_weights = o_chrom.node_weights # already dense

            distances, window_weights = self.fgw_distance_batch(g1=adjacency_matrices,
                                            g2=o_adjacency_matrices,
                                            x1=node_weights,
                                            x2=o_node_weights,
                                            alpha=alpha,
                                            cost=cost,
                                            gvmax=gvmax,
                                            scale_cost=scale_cost,
                                            mass=mass,
                                            num_cores=num_cores,
                                            )
            
            output_graph(adjacency_matrices, node_weights, 
                         parent_dir, self.name, self.sample_name, do_output_graph, sparse=False)
            output_graph(o_adjacency_matrices, o_node_weights, 
                         parent_dir, o_chrom.name, o_chrom.sample_name, do_output_graph, sparse=False)

            # Recompute max_graph for return value 
            # Used for diagnostics
            max_graph = np.max(np.maximum(adjacency_matrices, 0), axis=(1, 2))
            o_max_graph = np.max(np.maximum(o_adjacency_matrices, 0), axis=(1, 2))
            result = (distances, window_weights, max_graph, o_max_graph,
                      np.full((len(distances), 4), np.nan), np.full((len(distances), 2), np.nan))

        elif method in ["diffusion", "random_walk"]:

            distances, window_weights, stationary_dist, shapley_scores = self.gsp_batch(o_chrom, kernel_type=method, mu=mu,
                                                       compare_method=compare_method, cross=cross, ssp=ssp,
                                                       num_cores=num_cores, report_stationary_dist=report_stationary_dist,
                                                       live_bin_rule=live_bin_rule, min_live_bins=min_live_bins,
                                                       shapley=shapley, pool=pool)

            output_graph(self.adjacency_matrices, self.node_weights,
                         parent_dir, self.name, self.sample_name, do_output_graph, sparse=True)
            output_graph(o_chrom.adjacency_matrices, o_chrom.node_weights,
                         parent_dir, o_chrom.name, o_chrom.sample_name, do_output_graph, sparse=True)

            # For DW, we don't have max_graphs in the same sense as FGW
            # Lets return array of same shape of nans
            nans = np.full_like(distances, np.nan)
            result = (distances, window_weights, nans, nans, stationary_dist, shapley_scores)

        elif method == "w":

            distances, window_weights = self.wasserstein_batch(o_chrom, feat=feat, weight=weight, num_cores=num_cores)

            output_graph(self.adjacency_matrices, self.node_weights,
                         parent_dir, self.name, self.sample_name, do_output_graph, sparse=True)
            output_graph(o_chrom.adjacency_matrices, o_chrom.node_weights,
                         parent_dir, o_chrom.name, o_chrom.sample_name, do_output_graph, sparse=True)

            nans = np.full_like(distances, np.nan)
            result = (distances, window_weights, nans, nans, np.full((len(distances), 4), np.nan),
                      np.full((len(distances), 2), np.nan))

        elif method == "JSD":
            # Apply the old JSD distance function
            distances, window_weights = self.emd_jsd_batch(o_chrom, method="jsd", num_cores=num_cores)

            output_graph(self.adjacency_matrices, self.node_weights,
                         parent_dir, self.name, self.sample_name, do_output_graph, sparse=True)
            output_graph(o_chrom.adjacency_matrices, o_chrom.node_weights,
                         parent_dir, o_chrom.name, o_chrom.sample_name, do_output_graph, sparse=True)

            nans = np.full_like(distances, np.nan)
            result = (distances, window_weights, nans, nans, np.full((len(distances), 4), np.nan),
                      np.full((len(distances), 2), np.nan))

        elif method == "EMD":
            # Apply the old EMD distance function
            distances, window_weights = self.emd_jsd_batch(o_chrom, method="emd", num_cores=num_cores)

            output_graph(self.adjacency_matrices, self.node_weights,
                         parent_dir, self.name, self.sample_name, do_output_graph, sparse=True)
            output_graph(o_chrom.adjacency_matrices, o_chrom.node_weights,
                         parent_dir, o_chrom.name, o_chrom.sample_name, do_output_graph, sparse=True)

            nans = np.full_like(distances, np.nan)
            result = (distances, window_weights, nans, nans, np.full((len(distances), 4), np.nan),
                      np.full((len(distances), 2), np.nan))

        return result









    
        
        

