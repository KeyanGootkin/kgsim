# pylint: skip-file
import pytest

from kgsim.dhybridr import TurbSim

import numpy as np
import matplotlib.pyplot as plt

def test_main():
    s = TurbSim('/Users/keyan/code/data/sims/trace', debug=True, verbose=True)
    print(s)
    assert False