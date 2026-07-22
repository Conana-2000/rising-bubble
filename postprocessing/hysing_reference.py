"""
Load Hysing et al. 2009 TC1 reference data from Featflow benchmark files.

Data source: https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/bubble/bubble_reference.html

File naming: c{case}g{group}l{level}.txt
  case:  1 = TC1, 2 = TC2
  group: 1 = TP2D, 2 = FreeLIFE, 3 = MooNMD
  level: refinement level (TP2D: l4=1/h=40, l5=80, l6=160, l7=320)

Columns: time, area, circularity, center_of_mass_y, rise_velocity_y
"""
import numpy as np
import os

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reference')

def load_tp2d(h_inv=40):
    """Load TP2D (group 1) reference data for TC1.
    h_inv: 40, 80, 160, or 320 (corresponding to levels 4-7)."""
    level = {40: 4, 80: 5, 160: 6, 320: 7}[h_inv]
    fname = os.path.join(_DATA_DIR, f'c1g1l{level}.txt')
    d = np.loadtxt(fname)
    return {'t': d[:, 0], 'area': d[:, 1], 'circ': d[:, 2], 'yc': d[:, 3], 'Vc': d[:, 4]}


def load_freelife(h_inv=40):
    """Load FreeLIFE (group 2) reference data for TC1.
    h_inv: 40, 80, or 160 (corresponding to levels 1-3)."""
    level = {40: 1, 80: 2, 160: 3}[h_inv]
    fname = os.path.join(_DATA_DIR, f'c1g2l{level}.txt')
    d = np.loadtxt(fname)
    return {'t': d[:, 0], 'area': d[:, 1], 'circ': d[:, 2], 'yc': d[:, 3], 'Vc': d[:, 4]}


def load_moonmd(h_inv=40):
    """Load MooNMD (group 3) reference data for TC1.
    h_inv: 40, 80, 160, or 320 (corresponding to levels 1-4)."""
    level = {40: 1, 80: 2, 160: 3, 320: 4}[h_inv]
    fname = os.path.join(_DATA_DIR, f'c1g3l{level}.txt')
    d = np.loadtxt(fname)
    return {'t': d[:, 0], 'area': d[:, 1], 'circ': d[:, 2], 'yc': d[:, 3], 'Vc': d[:, 4]}
