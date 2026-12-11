"""semlift: lift 2D instance labels (from `labeler/`) onto 3D Gaussian splats, align splats across cameras, compare.

Every module is a DVC stage (`python -m semlift.<module> --help`); see ../dvc.yaml and ../README.md.
Stages run in different Python envs (hloc / mip-splatting / SparseGS / DA3), so modules take every parameter on the
command line and import only what their own env has.
Exceptions: `segeval` (SAM 3 on renders of a plain splat vs the labels) and `vlfeat` (DINOv2 / SigLIP2 class anchors,
anchor-similarity segmentation of the same renders) are not stages; they run in this repo's .venv.
"""
