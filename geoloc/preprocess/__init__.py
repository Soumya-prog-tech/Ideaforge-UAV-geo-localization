"""Map preprocessing for the shipped solution (`code/preprocess`, submission plan stage S4).

    scenes.py   find the GeoTIFFs of /data/map, per-scene valid-pixel percentile stretch to 8 bit
    mosaic.py   all scenes -> one UTM map on a common grid (first scene wins where they overlap) -> COG
    run.py      the whole job: map -> feature store (DINOv2, PCA) -> map statistics -> the map the verify stage reads
"""
