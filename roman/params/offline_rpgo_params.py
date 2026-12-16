###########################################################
#
# offline_rpgo_params.py
#
# Params for ROMAN offline RPGO SLAM.
#
# Authors: Mason Peterson
#
# Jan. 15, 2025
#
###########################################################

import numpy as np

from dataclasses import dataclass
from typing import List
import os
import yaml

@dataclass
class OfflineRPGOParams:
    
    # odometrys closure covariance params
    odom_t_std: float = 0.1
    odom_r_std: float = np.deg2rad(0.5)
    
    # loop closure covariance params
    lc_t_std: float = 1.0
    lc_r_std: float = np.deg2rad(2.0)
    
    # sparse or dense
    sparsified: bool = True

    # Outlier rejection (roman.offline_rpgo.gnc.pcm_gnc_pgo):
    #   1. PCM Simple keeps pairwise-consistent loop closures per robot pair. Thresholds are the
    #      maximum cycle error per node traversed: translation [m/node], rotation [rad/node].
    #   2. GNC over odometry + PCM loop closures (inlier cost threshold gnc_seed_barc_sq) gives the
    #      initial estimate.
    #   3. GNC over all loop closures (gnc_barc_sq), warm-started from stage 2 with PCM loop closures
    #      as the initial inliers.
    # GNC thresholds are factor costs 0.5 * (squared Mahalanobis distance) under lc_t_std / lc_r_std.
    # A non-positive PCM threshold skips stages 1-2: plain GNC over all loop closures.
    pcm_t_simple_thresh: float = 0.1
    pcm_r_simple_thresh: float = 0.01
    gnc_seed_barc_sq: float = 0.9
    gnc_barc_sq: float = 3.0

    @classmethod
    def from_yaml(cls, yaml_file):
        with open(yaml_file, 'r') as f:
            params = yaml.full_load(f)
        return cls(**params)