import sys
import click
from logging.config import fileConfig
import os

# Add parent folder to PATH if chia_rep is not installed
sys.path.append('..')
import hichiarep

# To allow logging INFO level statements to stdout
# fileConfig('log.conf')
# script_dir = os.path.dirname(os.path.abspath(__file__))
# log_conf_path = os.path.join(script_dir, 'log.conf')
# fileConfig(log_conf_path)
# 
# def parse_density_method(ctx, param, value):
#     '''
#     Deprecated
#     '''
#     try:
#         # Should automatically parse the string "0.8" to float 0.8 e.t.c
#         return float(value)
#     except ValueError:
#         # Otherwise, just return the string e.g. "L2"
#         return value
    
# @click.option('-d', '--density-method', default='L2', callback=parse_density_method)

def parse_float(ctx, param, value):
    try:
        # Should automatically parse the string "0.8" to float 0.8 e.t.c
        return float(value)
    except ValueError:
        # Otherwise, just return the string e.g. "L2"
        return value

# Fixed settings, no longer exposed as options
CROSS = False                # direct comparison, no cross terms
COVERAGE_WEIGHTING = 'mult'  # A_ij * (b_i + b_j)
GAMMA = None                 # only used by the other coverage weightings
LIVE_BIN_RULE = 'either'     # drop bins dead on either side of a window pair
MIN_LIVE_BINS = 10           # windows with fewer live bins are skipped (nan)
REPORT_STATIONARY_DIST = False  # whether to report the distance of each random walk to its stationary distribution

@click.command()
@click.version_option(hichiarep.__version__)
@click.argument('input_data_file', type=click.Path(exists=True))
@click.argument('chrom_size_file', type=click.Path(exists=True))
@click.argument('compare_list_file', type=click.Path(exists=True))
@click.argument('window_size', default=5000000, type=int)
@click.argument('bin_size', default=10000, type=int)
@click.argument('chroms_to_load', nargs=-1)
@click.option('-l', '--min-hic-value', default=1, type=int)
@click.option('-b', '--min-bedgraph-value', default=1, type=int)
@click.option('-g', '--do-output-graph', default=False, type=bool)
@click.option('-o', '--output-dir', default='output', type=str)
@click.option('-w', '--window-stride', default=2, type=int)
@click.option('-p', '--num-peaks', default=None, type=int, deprecated=True)
@click.option('--normalization', default='NONE', type=str)
@click.option('--method', default='random_walk', type=str)
@click.option('--mu', default=5, type=float)
@click.option('--compare-method', default='spearman', type=str)
@click.option('--ba-mult', default=1, type=int)
@click.option('--ssp', default=None, type=float)
@click.option('--num-cores', default=1, type=int)
@click.option('--diagnostic-plots', default=True, type=bool)
@click.option('--ablation', default='None', type=click.Choice(hichiarep.genome_bin_data.ABLATIONS))
@click.option('--fixed-seed', default=False, type=bool)
@click.option('--shapley', default=False, type=bool)
@click.option('--genomic-location', default='all', type=str)
@click.option('--vector-stat', default='max', type=click.Choice(hichiarep.genome_bin_data.VECTOR_STATS))
@click.option('--alignment', default=False, type=bool)
def main(input_data_file, chrom_size_file, compare_list_file, window_size, bin_size, chroms_to_load,
         min_hic_value, min_bedgraph_value, do_output_graph, output_dir, window_stride, num_peaks,
         normalization, method, mu, compare_method, ba_mult, ssp, num_cores, diagnostic_plots,
         ablation, fixed_seed, shapley, genomic_location, vector_stat, alignment):

    # Make the log file path within the output directory
    os.makedirs(output_dir, exist_ok=True)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    log_conf_path = os.path.join(script_dir, 'log.conf')
    log_file_path = os.path.join(output_dir, 'input.log').replace(os.sep, '/')
    fileConfig(log_conf_path, defaults={'logfilename': log_file_path})

    click.echo(f"Running HiChIA-Rep v{hichiarep.__version__}")
    
    if 'all' in chroms_to_load or len(chroms_to_load) == 0:
        chroms_to_load = None

    # Names the folder of the results by the options that change them (not the fixed settings above)
    param_str = f'{window_size}.{bin_size}.{normalization}.{method}.{mu}.{compare_method}.{ba_mult}.{ssp}.{ablation}'
    param_str += f'.{shapley}.{vector_stat}.{alignment}'

    if genomic_location != 'all':
        # Keep the outputs of each region apart, named by the window that is compared
        chrom, start, end = hichiarep.parse_genomic_location(genomic_location, chrom_size_file, bin_size)
        param_str += f'.{chrom}_{start}-{end}'
    else:
        param_str += '.all'

    sample_data_dict = hichiarep.read_data(input_data_file, chrom_size_file, chroms_to_load,
                                          window_size=window_size, window_stride=window_stride, normalization=normalization,
                                          bin_size=bin_size, output_dir=output_dir, num_peaks=num_peaks, base_chrom='chr1',
                                          min_hic_value=min_hic_value, min_bedgraph_value=min_bedgraph_value, ba_mult=ba_mult, coverage_weighting=COVERAGE_WEIGHTING,
                                          ablation=ablation, fixed_seed=fixed_seed, gamma=GAMMA, shapley=shapley,
                                          genomic_location=genomic_location, num_cores=num_cores,
                                          vector_stat=vector_stat, alignment=alignment)

    hichiarep.preprocess(sample_data_dict, both_peak_support=False,
                        output_dir=output_dir, diagnostic_plots=diagnostic_plots)

    scores_unweighted, scores_weighted = hichiarep.compare(sample_data_dict,
                              compare_list_file=compare_list_file, method=method,
                              do_output_graph=do_output_graph, output_dir=output_dir,
                              mu=mu, compare_method=compare_method, cross=CROSS,
                              ssp=ssp,
                              num_cores=num_cores, param_str=param_str,
                              report_stationary_dist=REPORT_STATIONARY_DIST,
                              live_bin_rule=LIVE_BIN_RULE, min_live_bins=MIN_LIVE_BINS,
                              shapley=shapley, alignment=alignment)

    hichiarep.output_to_csv(scores_weighted, scores_unweighted,
                           output_dir=output_dir, param_str=param_str)

if __name__ == '__main__':
    main()
