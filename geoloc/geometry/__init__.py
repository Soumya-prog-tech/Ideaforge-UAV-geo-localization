"""Camera and coordinate geometry (online step 1).

Will contain: camera model and undistortion; rotation from roll/pitch/yaw; the
ground-plane homography x ~ K [r1 r2 t] (X, Y, 1)^T and its inverse to warp images
top-down, north-up at map resolution; image-centre ray -> ground point; and
UTM <-> lat/lon <-> map-pixel conversions.
"""
