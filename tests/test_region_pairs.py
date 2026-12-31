"""The ground-truth homography of the region pairs (geoloc/synth/region_pairs.py): a ground point seen at a photo pixel lands on the same map pixel through H_0to1."""

import numpy as np
from rasterio import Affine

from geoloc.geometry.attitude import rotation_world_to_camera_official
from geoloc.geometry.camera import intrinsics_from_focal
from geoloc.geometry.homography import apply_homography, ground_to_image_homography, normalisation_homography
from geoloc.synth.region_pairs import gt_homography


def test_gt_homography_maps_the_tile_pixel_of_a_ground_point_to_its_map_pixel():
    K = intrinsics_from_focal(200.0, 320, 256)
    w1, h1, s = 160, 128, 0.5                                        # the photo is pre-scaled by 0.5 before the warp
    K_pre = np.diag([s, s, 1.0]) @ K
    R = rotation_world_to_camera_official(35.0, 7.0, -3.0)          # the TRUE pose
    C = np.array([5000.0, 7000.0, 220.0])
    # the tile was built with a WRONG heading (+3 deg) and a position 10 m off: the truth must not depend on that
    R_aug = rotation_world_to_camera_official(38.0, 7.0, -3.0)
    view = normalisation_homography(K_pre, R_aug, np.array([5010.0, 6995.0, 220.0]), w1, h1, gsd_m=1.2, anchor="nadir")
    tf = Affine(1.2, 0, 4600.0, 0, -1.2, 7500.0)                     # map tile pixel -> UTM
    H = gt_homography(view.H, K_pre, R, C, tf)
    rng = np.random.default_rng(0)
    ground = np.c_[rng.uniform(4900, 5100, 20), rng.uniform(6900, 7100, 20)]
    photo = apply_homography(ground_to_image_homography(K_pre, R, C), ground)       # where the TRUE camera sees the points (pre-scaled px)
    tile = apply_homography(view.H, photo)                                           # where the augmented tile shows them
    want = np.c_[(ground[:, 0] - tf.c) / 1.2, (tf.f - ground[:, 1]) / 1.2]          # their pixels in the map tile
    np.testing.assert_allclose(apply_homography(H, tile), want, atol=1e-6)
