###########################################################
#
# pcm_simple.py
#
# Pairwise consistent measurement set maximization (PCM) with the
# "simple" per-node drift thresholds, for offline batch outlier
# rejection of loop closures before pose graph optimization.
#
# The pairwise test replicates Kimera-RPGO's PcmSimple3D: two loop
# closures between the same pair of robots are consistent if the cycle
# odometry_A + LC_2 + odometry_B + LC_1^-1 closes to within
# trans_thresh [m] and rot_thresh [rad] per node traversed. Intra-robot
# loop closures must also pass the same test against odometry alone.
# The largest consistent set per robot pair is found with CLIPPER.
#
# Authors: Mason Peterson
#
###########################################################

import numpy as np
import clipperpy
from typing import Dict, List, Tuple

import gtsam


def _inv(T: np.ndarray) -> np.ndarray:
    """Inverse of a batch of SE(3) matrices (..., 4, 4)."""
    out = np.zeros_like(T)
    R_t = np.swapaxes(T[..., :3, :3], -1, -2)
    out[..., :3, :3] = R_t
    out[..., :3, 3] = -(R_t @ T[..., :3, 3, None])[..., 0]
    out[..., 3, 3] = 1.0
    return out


def _rot_angle_and_log_trans_norm(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    For a batch of SE(3) matrices, the rotation angle and the norm of the translational part of the
    SE(3) logarithm (gtsam.Pose3.Logmap(T)[3:]), which is the error Kimera-RPGO's PCM Simple uses.
    """
    R, t = T[..., :3, :3], T[..., :3, 3]
    cos = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos)
    sin = np.sqrt(1.0 - cos ** 2)
    w = np.stack([R[..., 2, 1] - R[..., 1, 2],
                  R[..., 0, 2] - R[..., 2, 0],
                  R[..., 1, 0] - R[..., 0, 1]], axis=-1) / 2.0
    w *= np.where(sin > 1e-9, theta / np.maximum(sin, 1e-12), 1.0)[..., None]  # rotation vector
    # u = V^-1 t, with V^-1 = I - 1/2 [w] + k [w]^2
    theta_sq = theta ** 2
    k = np.where(theta > 1e-4,
                 (1.0 - theta * sin / np.maximum(2.0 * (1.0 - cos), 1e-300)) / np.maximum(theta_sq, 1e-300),
                 1.0 / 12.0)
    w_x_t = np.cross(w, t)
    u = t - 0.5 * w_x_t + k[..., None] * np.cross(w, w_x_t)
    return theta, np.linalg.norm(u, axis=-1)


def odometry_trajectories(
    odom_edges: List[Tuple[int, int, np.ndarray]],
    initial_poses: Dict[int, np.ndarray]
) -> Tuple[Dict[int, np.ndarray], Dict[int, int]]:
    """
    Chain each robot's odometry edges into a trajectory.

    Args:
        odom_edges (List[Tuple[int, int, np.ndarray]]): (key_from, key_to, T_from_to) between consecutive
            poses of the same robot, at most one edge leaving each pose.
        initial_poses (Dict[int, np.ndarray]): Initial pose (4x4) of every key, used to anchor each robot's
            first pose.

    Returns:
        Tuple[Dict[int, np.ndarray], Dict[int, int]]: pose (4x4) of every key in its robot's odometry frame
            and the key's node number (number of odometry edges from the robot's first pose).
    """
    next_edge = {k1: (k2, T) for k1, k2, T in odom_edges}
    has_prev = {k2 for _, k2, _ in odom_edges}
    poses, nodes = {}, {}
    for start in sorted(set(next_edge) - has_prev):
        k, T, n = start, initial_poses[start], 0
        while k not in poses:
            poses[k], nodes[k] = T, n
            if k not in next_edge:
                break
            k_next, T_step = next_edge[k]
            k, T, n = k_next, T @ T_step, n + 1
    for k, T in initial_poses.items():  # poses with no odometry
        if k not in poses:
            poses[k], nodes[k] = T, 0
    return poses, nodes


def pcm_simple(
    loop_closures: List[Tuple[int, int, np.ndarray]],
    odom_poses: Dict[int, np.ndarray],
    odom_nodes: Dict[int, int],
    trans_thresh: float,
    rot_thresh: float,
    chunk_size: int = 1024
) -> np.ndarray:
    """
    Select the largest pairwise-consistent set of loop closures for each robot pair.

    Args:
        loop_closures (List[Tuple[int, int, np.ndarray]]): (key_1, key_2, T_1_2) loop closure measurements.
            Keys are gtsam.Symbol keys whose character identifies the robot.
        odom_poses (Dict[int, np.ndarray]): Pose of every key in its robot's odometry frame
            (see odometry_trajectories).
        odom_nodes (Dict[int, int]): Node number of every key along its robot's odometry.
        trans_thresh (float): Maximum cycle translation error per node [m].
        rot_thresh (float): Maximum cycle rotation error per node [rad].
        chunk_size (int, optional): Rows of the consistency matrix computed at once (bounds memory).

    Returns:
        np.ndarray: Sorted indices (into loop_closures) of the selected loop closures.
    """
    groups = {}
    for i, (k1, k2, _) in enumerate(loop_closures):
        robots = tuple(sorted((gtsam.Symbol(k1).chr(), gtsam.Symbol(k2).chr())))
        groups.setdefault(robots, []).append(i)

    selected = []
    for (robot_a, robot_b), idx in sorted(groups.items()):
        idx = np.array(idx)
        # orient every loop closure from robot_a to robot_b
        ka, kb, Z = [], [], []
        for i in idx:
            k1, k2, T = loop_closures[i]
            if gtsam.Symbol(k1).chr() != robot_a:
                k1, k2, T = k2, k1, _inv(T)
            ka.append(k1); kb.append(k2); Z.append(T)
        Ta = np.array([odom_poses[k] for k in ka])
        Tb = np.array([odom_poses[k] for k in kb])
        na = np.array([odom_nodes[k] for k in ka])
        nb = np.array([odom_nodes[k] for k in kb])
        Z = np.array(Z)

        if robot_a == robot_b:  # intra-robot: loop closure must agree with odometry
            theta, trans = _rot_angle_and_log_trans_norm(_inv(Ta) @ Tb @ _inv(Z))
            n_nodes = np.abs(na - nb) + 1
            ok = (trans / n_nodes < trans_thresh) & (theta / n_nodes < rot_thresh)
            idx, Ta, Tb, na, nb, Z = idx[ok], Ta[ok], Tb[ok], na[ok], nb[ok], Z[ok]

        n = len(idx)
        if n <= 1:
            selected.extend(idx.tolist())
            continue

        # Consistency of loop closures k < l (Kimera-RPGO ordering):
        # cycle = (Ta_k^-1 Ta_l Z_l)^-1 Z_k Tb_k^-1 Tb_l
        Ta_inv, Tb_inv, Z_inv = _inv(Ta), _inv(Tb), _inv(Z)
        consistent = np.zeros((n, n), dtype=bool)
        for start in range(0, n - 1, chunk_size):
            k = np.arange(start, min(start + chunk_size, n))[:, None]
            l = np.arange(start, n)[None, :]
            cycle = Z_inv[l] @ Ta_inv[l] @ Ta[k] @ Z[k] @ Tb_inv[k] @ Tb[l]
            theta, trans = _rot_angle_and_log_trans_norm(cycle)
            n_nodes = np.abs(na[k] - na[l]) + np.abs(nb[k] - nb[l]) + 2
            consistent[k, l] = (trans / n_nodes < trans_thresh) & (theta / n_nodes < rot_thresh)
        consistent = np.triu(consistent, 1)
        M = (consistent | consistent.T).astype(np.float64)
        np.fill_diagonal(M, 1.0)

        clipper = clipperpy.CLIPPER(clipperpy.invariants.PairwiseInvariant(), clipperpy.Params())
        clipper.set_matrix_data(M=M, C=M)
        clipper.solve_as_maximum_clique()
        selected.extend(idx[np.array(clipper.get_solution().nodes, dtype=np.int64)].tolist())

    return np.array(sorted(selected), dtype=np.int64)
