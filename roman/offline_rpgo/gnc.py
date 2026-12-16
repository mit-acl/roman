###########################################################
#
# gnc.py
#
# Robust multi-robot pose graph optimization with graduated
# non-convexity (GNC, truncated least squares) in GTSAM, seeded by
# PCM Simple outlier rejection:
#   1. PCM Simple selects pairwise-consistent loop closures per robot pair.
#   2. GNC over odometry + the PCM loop closures gives the initial estimate
#      (this matches Kimera-RPGO with PCM and GNC both enabled).
#   3. GNC over odometry + ALL loop closures, warm-started from stage 2's
#      estimate with initial weights 1 for PCM loop closures and 0 for the
#      rest, so loop closures PCM rejected can be re-admitted.
#
# Authors: Mason Peterson
#
###########################################################

import os
import time
import numpy as np
from typing import List, Optional, Tuple

import gtsam

from roman.offline_rpgo.pcm_simple import odometry_trajectories, pcm_simple
from roman.params.offline_rpgo_params import OfflineRPGOParams


def gnc_optimize(
    graph: gtsam.NonlinearFactorGraph,
    initial: gtsam.Values,
    known_inliers: List[int],
    inlier_cost_threshold: float,
    initial_weights: Optional[np.ndarray] = None
) -> Tuple[gtsam.Values, np.ndarray]:
    """
    GNC (truncated least squares) with Levenberg-Marquardt.

    Args:
        graph (gtsam.NonlinearFactorGraph): Factor graph.
        initial (gtsam.Values): Initial estimate.
        known_inliers (List[int]): Factor indices that are always inliers (odometry, priors).
        inlier_cost_threshold (float): Factor cost (0.5 * squared Mahalanobis distance) above which a
            factor is treated as an outlier.
        initial_weights (Optional[np.ndarray], optional): Weight of every factor for the first
            least-squares solve. Defaults to all ones.

    Returns:
        Tuple[gtsam.Values, np.ndarray]: Optimized values and final factor weights.
    """
    params = gtsam.GncLMParams(gtsam.LevenbergMarquardtParams())
    params.setLossType(gtsam.GncLossType.TLS)
    params.setKnownInliers(known_inliers)
    optimizer = gtsam.GncLMOptimizer(graph, initial, params)
    optimizer.setInlierCostThresholds(inlier_cost_threshold)
    if initial_weights is not None:
        optimizer.setWeights(np.asarray(initial_weights, dtype=np.float64))
    result = optimizer.optimize()
    return result, np.asarray(optimizer.getWeights())


def write_result_g2o(input_g2o: str, output_g2o: str, values: gtsam.Values):
    """Write optimized vertices followed by the input file's edges (keeps robot-symbol keys)."""
    with open(input_g2o, 'r') as f_in, open(output_g2o, 'w') as f_out:
        for key in values.keys():
            pose = values.atPose3(key)
            t, q = pose.translation(), pose.rotation().toQuaternion()
            f_out.write(f"VERTEX_SE3:QUAT {key} {t[0]:.9g} {t[1]:.9g} {t[2]:.9g} "
                        f"{q.x():.9g} {q.y():.9g} {q.z():.9g} {q.w():.9g}\n")
        for line in f_in:
            if line.startswith('EDGE'):
                f_out.write(line)


def pcm_gnc_pgo(
    g2o_file: str,
    output_dir: str,
    params: OfflineRPGOParams,
    verbose: bool = True
) -> str:
    """
    Robust pose graph optimization of a multi-robot g2o file (odometry + loop closures).

    Args:
        g2o_file (str): Input g2o with VERTEX_SE3:QUAT initial poses (each robot in its own odometry
            frame) and EDGE_SE3:QUAT odometry and loop closure measurements.
        output_dir (str): Writes result.g2o (optimized vertices + input edges) and
            loop_closures.csv (per loop closure: keys, PCM inlier, final GNC weight).
        params (OfflineRPGOParams): Outlier rejection parameters. If either PCM threshold is
            non-positive, PCM is skipped and a single GNC runs over all loop closures from the
            input poses with gnc_barc_sq.
        verbose (bool, optional): Print progress.

    Returns:
        str: Path of the result g2o file.
    """
    graph_in, initial = gtsam.readG2o(g2o_file, True)
    # odometry: the first edge from each pose to the next pose of the same robot. Every other edge,
    # including repeated or reversed edges between consecutive poses, is a loop closure.
    odom_factors, lc_factors, odom_from = [], [], set()
    for i in range(graph_in.size()):
        f = graph_in.at(i)
        k1, k2 = f.keys()
        s1, s2 = gtsam.Symbol(k1), gtsam.Symbol(k2)
        if s1.chr() == s2.chr() and s2.index() == s1.index() + 1 and k1 not in odom_from:
            odom_from.add(k1)
            odom_factors.append(f)
        else:
            lc_factors.append(f)

    # factor order: odometry, prior, loop closures
    graph = gtsam.NonlinearFactorGraph()
    for f in odom_factors:
        graph.add(f)
    first_key = odom_factors[0].keys()[0] if odom_factors else lc_factors[0].keys()[0]
    graph.add(gtsam.PriorFactorPose3(first_key, initial.atPose3(first_key),
                                     gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)))
    n_known = graph.size()
    known_inliers = list(range(n_known))
    for f in lc_factors:
        graph.add(f)
    n_lc = len(lc_factors)

    use_pcm = params.pcm_t_simple_thresh > 0 and params.pcm_r_simple_thresh > 0
    pcm_inlier = np.zeros(n_lc, dtype=bool)
    if use_pcm:
        t0 = time.time()
        initial_poses = {k: initial.atPose3(k).matrix() for k in initial.keys()}
        odom_poses, odom_nodes = odometry_trajectories(
            [(f.keys()[0], f.keys()[1], f.measured().matrix()) for f in odom_factors], initial_poses)
        lcs = [(f.keys()[0], f.keys()[1], f.measured().matrix()) for f in lc_factors]
        pcm_inlier[pcm_simple(lcs, odom_poses, odom_nodes,
                              params.pcm_t_simple_thresh, params.pcm_r_simple_thresh)] = True
        if verbose:
            print(f"PCM: {pcm_inlier.sum()} / {n_lc} loop closures consistent ({time.time() - t0:.1f} s)")

        # Stage 2: GNC over odometry + PCM loop closures -> initial estimate
        t0 = time.time()
        seed_graph = gtsam.NonlinearFactorGraph()
        for i in range(n_known):
            seed_graph.add(graph.at(i))
        for i in np.flatnonzero(pcm_inlier):
            seed_graph.add(lc_factors[i])
        estimate, seed_weights = gnc_optimize(seed_graph, initial, known_inliers, params.gnc_seed_barc_sq)
        if verbose:
            print(f"GNC over PCM loop closures: {int((seed_weights[n_known:] > 0.5).sum())} inliers "
                  f"({time.time() - t0:.1f} s)")
        initial_weights = np.concatenate([np.ones(n_known), pcm_inlier.astype(np.float64)])
    else:
        estimate, initial_weights = initial, None

    # Stage 3: GNC over all loop closures, warm-started
    t0 = time.time()
    result, weights = gnc_optimize(graph, estimate, known_inliers, params.gnc_barc_sq, initial_weights)
    lc_weights = weights[n_known:]
    if verbose:
        print(f"GNC over all loop closures: {int((lc_weights > 0.5).sum())} / {n_lc} inliers "
              f"({time.time() - t0:.1f} s)")

    os.makedirs(output_dir, exist_ok=True)
    result_g2o = os.path.join(output_dir, "result.g2o")
    write_result_g2o(g2o_file, result_g2o, result)
    with open(os.path.join(output_dir, "loop_closures.csv"), 'w') as f:
        f.write("key_1,key_2,pcm_inlier,gnc_weight\n")
        for lc, pcm_in, w in zip(lc_factors, pcm_inlier, lc_weights):
            k1, k2 = lc.keys()
            f.write(f"{gtsam.Symbol(k1).string()},{gtsam.Symbol(k2).string()},{int(pcm_in)},{w:.6g}\n")
    return result_g2o
