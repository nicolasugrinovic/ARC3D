"""Choosing which frames an object is reconstructed from.

`select_best_view` picks one keyframe per object per camera, `cross_view_assoc`
decides which of those masks are the same object across cameras, and
`select_best_crossview` picks the one frame per cross-view group that the asset
is finally generated from.
"""
