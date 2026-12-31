"""Search-window crop and coarse localisation (online steps 2-3).

Will contain: step 2 loading map features within prior +/- (5 km + half footprint +
margin); step 3 FFT-based correlation of query features against the window over a few
rotations and the neighbouring scale level -> heatmap -> NMS top-K peaks, plus peak
ratio and top-K spread for confidence.
"""
