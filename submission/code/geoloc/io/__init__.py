"""Dataset loaders and output writing.

Will contain: loaders for UAV-VisLoc (and later other EO/IR datasets / organiser data)
returning images + metadata (altitude, attitude, camera) + ground truth; prior simulation
(uniform in a 5 km disc, fixed seed); and the step-6 output CSV writer
(`name, status, latitude, longitude, confidence`).
"""
