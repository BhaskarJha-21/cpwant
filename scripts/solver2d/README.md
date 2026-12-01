# 2D quasi-static CPW cross-section solver (critic round 4)
Reproduces the FDTD through-line Z0 on the same mesh lines (within 0.6 ohm), showing the pre-z-refinement
feed deficit is discretisation error. Run from this folder: `PYTHONPATH=../../src python cpw2d_table.py`.
`cpw2d.py` fine-mesh reference (conformal 50 ohm to ~1%), `zref.py` effect of z-lines, `conv_analysis.py` CIs,
`val_extra.py` CST/HFSS-vs-measurement IoU baselines.
