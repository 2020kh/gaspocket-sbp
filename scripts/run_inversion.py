"""Monte Carlo inversion of the reference data set (Sect. 6.1, Fig. 6, Table 3).

Usage (from this folder):  python run_inversion.py [NMC]      default NMC = 20; the article uses 50
Reads  ../figures/profiles_mult.npz
Writes ../figures/inversion_results.json and ../figures/summary_inversion.txt
"""
import runpy
import sys

import _setup_path  # noqa: F401

sys.argv = ['gaspocket.invert'] + sys.argv[1:]
runpy.run_module('gaspocket.invert', run_name='__main__')
