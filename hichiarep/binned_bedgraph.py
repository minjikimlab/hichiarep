"""
Binned binding affinity of a bedgraph file, read in one pass

pyBedGraph parses a bedgraph line by line in Python, which takes most of the time of loading a
sample although only one statistic of every bin (its maximum or its mean) is used. `read_binned`
parses the file in chunks with the C parser of pandas and reduces each chunk to the bins. It
returns the values of

    bedgraph = BedGraph(chrom_size_file, bedgraph_file, chroms_to_load=chroms_to_load,
                        ignore_missing_bp=False, min_value=min_value)
    bedgraph.load_chrom_data(chrom_name)
    bedgraph.stats(start_list=start_list, end_list=end_list, stat=stat, chrom_name=chrom_name)

for the bins [k * bin_size, (k + 1) * bin_size) of every chromosome, or None for a file that
does not meet what the reduction assumes (see `read_binned`). The caller then loads the
file with pyBedGraph, so the binding affinity of a sample does not depend on which of the two
readers was used (up to rounding for the mean)
"""
import csv
import logging
import math

import numpy as np
import pandas as pd

log = logging.getLogger()

# Lines parsed at a time, about 0.2 GB of parsed columns
CHUNK_LINES = 5000000

# A bedgraph line is: chrom start end value
NUM_FIELDS = 4

# Lines that may precede the data. pyBedGraph skips them as chromosomes without a size
HEADER_PREFIXES = ('track', 'browser', '#')


def count_header_lines(bedgraph_file, chrom_sizes):
    """
    Number of leading track / browser / comment lines of a bedgraph file
    """
    num_header = 0
    with open(bedgraph_file) as in_file:
        for line in in_file:
            fields = line.split()
            if not line.startswith(HEADER_PREFIXES) or fields[0] in chrom_sizes:
                break
            num_header += 1
    return num_header


def update_binned(binned, start, end, value, bin_size, stat='max'):
    """
    Updates `binned` with the intervals [start, end) that overlap each bin

    `stat` 'max' raises each bin to the maximum `value` of its intervals. `stat` 'mean' adds
    `value` times the number of bp of the interval within the bin (the sum over the bp of the bin)

    Parameters
    ----------
    binned : np.ndarray
        Maximum (or sum over its bp) of each bin so far, modified in place
    start, end : np.ndarray
        Intervals in bp, each within the chromosome
    value : np.ndarray
        Value of each interval
    bin_size : int
        Binning resolution
    stat : str
        'max' or 'mean'
    """
    first_bin = start // bin_size
    last_bin = (end - 1) // bin_size
    if stat == 'max':
        np.maximum.at(binned, first_bin, value)
    else:
        # bp of each interval within its first bin
        first_bp = np.minimum(end, (first_bin + 1) * bin_size) - start
        binned += np.bincount(first_bin, weights=value * first_bp, minlength=binned.size)

    # An interval that crosses a bin boundary also counts for the bins after its first
    crossing = np.flatnonzero(last_bin > first_bin)
    if crossing.size:
        num_extra = last_bin[crossing] - first_bin[crossing]
        # 1 ... num_extra for each crossing interval
        offsets = np.arange(1, num_extra.sum() + 1) - np.repeat(np.cumsum(num_extra) - num_extra, num_extra)
        extra_bin = np.repeat(first_bin[crossing], num_extra) + offsets
        extra_value = np.repeat(value[crossing], num_extra)
        if stat == 'max':
            np.maximum.at(binned, extra_bin, extra_value)
        else:
            extra_bp = np.minimum(np.repeat(end[crossing], num_extra), (extra_bin + 1) * bin_size) - extra_bin * bin_size
            binned += np.bincount(extra_bin, weights=extra_value * extra_bp, minlength=binned.size)


def read_binned(bedgraph_file, chrom_sizes, bin_size, min_value=1, chroms_to_load=None, stat='max'):
    """
    Maximum or mean bedgraph value of every bin of every chromosome

    The value of a bin is the maximum over the intervals that overlap it and have a value
    >= `min_value`, and 0 if there is none (so a negative maximum is 0 as well), as in pyBedGraph.
    With `stat` 'mean' it is the mean over the bp of the bin instead, where a bp outside those
    intervals counts as 0 (pyBedGraph with ignore_missing_bp=False).
    That only holds for a file pyBedGraph reads without depending on the order of its lines, so
    None is returned (after a few lines for most of them) for a file with

    - lines that are not 4 tab separated fields, or track / browser / comment lines after the
      first data line
    - a start, end or value that pandas does not parse, or a nan value
    - intervals of a chromosome that overlap, are not sorted by start, are empty or end
      beyond the size of the chromosome
    - a chromosome whose lines are not consecutive, or without any value >= `min_value`

    Parameters
    ----------
    bedgraph_file : str
        Bedgraph file (text, not bigWig)
    chrom_sizes : dict[str, int]
        Size of each chromosome. Chromosomes of the file that are not in it are skipped
    bin_size : int
        Binning resolution
    min_value : float
        Minimum value of an interval to keep
    chroms_to_load : list, optional
        Chromosomes to load (default is all of `chrom_sizes`)
    stat : str
        'max' (default) or 'mean'

    Returns
    -------
    dict[str, np.ndarray] or None
        Key: name of each loaded chromosome that has lines in the file
        Value: float64 array holding the maximum (or mean) of each of its ceil(size / bin_size) bins.
        None if the file has to be read with pyBedGraph instead

    Raises
    ------
    RuntimeError
        If a chromosome of `chroms_to_load` is not in the file, as pyBedGraph does
    """
    def unsupported(reason):
        log.info(f'{bedgraph_file}: {reason}. Reading it with pyBedGraph instead')
        return None

    if chroms_to_load:
        chroms_to_load = set(chroms_to_load)

    binned = {}       # chromosome -> maximum (or sum over its bp, for the mean) of each bin
    last_end = {}     # chromosome -> end of its last kept interval (0: none kept yet)
    prev_chrom = None # Loaded chromosome of the previous line
    skipped = set()   # Chromosomes without a size

    try:
        reader = pd.read_csv(bedgraph_file, sep='\t', header=None, skiprows=count_header_lines(bedgraph_file, chrom_sizes),
                             dtype={0: 'category', 1: np.int64, 2: np.int64, 3: np.float64},
                             engine='c', quoting=csv.QUOTE_NONE, na_filter=False, skip_blank_lines=False,
                             # The round trip converter is the only one that always returns float(text)
                             float_precision='round_trip', chunksize=CHUNK_LINES)

        for chunk in reader:
            if chunk.shape[1] != NUM_FIELDS:
                return unsupported(f'lines have {chunk.shape[1]} tab separated fields instead of {NUM_FIELDS}')

            chrom_codes = chunk[0].cat.codes.to_numpy()
            chrom_names = list(chunk[0].cat.categories)
            starts = chunk[1].to_numpy()
            ends = chunk[2].to_numpy()
            values = chunk[3].to_numpy()

            # Runs of consecutive lines of one chromosome (few per chunk if sorted by chromosome)
            run_starts = np.concatenate(([0], np.flatnonzero(np.diff(chrom_codes)) + 1))
            run_ends = np.concatenate((run_starts[1:], [len(chrom_codes)]))

            for lo, hi in zip(run_starts, run_ends):
                chrom_name = chrom_names[chrom_codes[lo]]

                if chrom_name not in chrom_sizes:
                    if chrom_name.split() != [chrom_name]:
                        return unsupported(f'chromosome name "{chrom_name}" is empty or contains whitespace')
                    if chrom_name not in skipped:
                        log.warning(f'{chrom_name} of {bedgraph_file} was not included in the chromosome size file')
                        skipped.add(chrom_name)
                    continue

                if chroms_to_load is not None and chrom_name not in chroms_to_load:
                    continue

                if chrom_name != prev_chrom:
                    if chrom_name in binned:
                        return unsupported(f'the lines of {chrom_name} are not consecutive')
                    log.info(f'Reading in {chrom_name} ...')
                    binned[chrom_name] = np.zeros(math.ceil(chrom_sizes[chrom_name] / bin_size))
                    last_end[chrom_name] = 0
                    prev_chrom = chrom_name

                value = values[lo:hi]
                if np.isnan(value).any():
                    return unsupported(f'{chrom_name} has nan values')

                keep = value >= min_value
                start = starts[lo:hi][keep]
                end = ends[lo:hi][keep]
                value = value[keep]
                if start.size == 0:
                    continue

                # Sorted, non-empty, non-overlapping intervals within the chromosome
                if start[0] < last_end[chrom_name] or np.any(start[1:] < end[:-1]) or np.any(end <= start) \
                        or end[-1] > chrom_sizes[chrom_name]:
                    return unsupported(f'the intervals of {chrom_name} overlap, are not sorted or are outside the chromosome')
                last_end[chrom_name] = end[-1]

                if stat == 'max':
                    # Only positive values can raise the maximum of a bin above its initial 0
                    positive = value > 0
                    start, end, value = start[positive], end[positive], value[positive]
                update_binned(binned[chrom_name], start, end, value, bin_size, stat)

    except (ValueError, OverflowError) as error:
        # Includes pd.errors.ParserError (a line with more fields than the first) and EmptyDataError
        return unsupported(f'not parsed as {NUM_FIELDS} tab separated fields ({str(error).strip()})')

    for chrom_name in binned:
        if last_end[chrom_name] == 0:
            return unsupported(f'{chrom_name} has no value >= {min_value}')

        if stat == 'mean':
            # Sum over the bp of each bin -> mean. The last bin ends with the chromosome
            bin_start = np.arange(binned[chrom_name].size) * bin_size
            binned[chrom_name] /= np.minimum(bin_start + bin_size, chrom_sizes[chrom_name]) - bin_start

    # Check that all chroms that were specified were successfully loaded
    if chroms_to_load:
        for chrom_name in chroms_to_load:
            if chrom_name not in binned:
                error_msg = f'{chrom_name} was not found in {bedgraph_file}'
                log.critical(error_msg)
                raise RuntimeError(error_msg)

    return binned
