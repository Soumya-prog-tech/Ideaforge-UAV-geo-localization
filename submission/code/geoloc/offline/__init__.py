"""Offline map preparation (steps O1, O3, O4, O6).

Will contain: O1 reprojection of the satellite map to UTM and a multi-resolution
pyramid with a coordinate -> tile index; O3 dense, L2-normalised FP16 feature grids
of the whole map; O4 one grid per altitude band (~3 cell sizes); O6 chunked storage
(Zarr / NumPy memmap) plus a manifest of model versions, scales, CRS and checksums.
"""
