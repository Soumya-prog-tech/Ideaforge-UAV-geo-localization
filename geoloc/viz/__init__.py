"""Plotting helpers for notebooks and reports (matplotlib only).

    from geoloc.viz.maps import map_thumbnail, plot_tracks, show_frames
    thumb, extent = map_thumbnail("data/thermal_uav/Reference_map/changsha/ref.tif")
    plot_tracks(ax, meta, thumb, extent, color_by="split", crs="EPSG:32649")
    from geoloc.viz.priors import plot_prior_example   # priors, search areas, valid-map mask
"""
