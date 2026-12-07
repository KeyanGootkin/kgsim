# pylint: skip-file
import pytest

from kgsim.dhybridr import dHybridRinput

import numpy as np
import matplotlib.pyplot as plt

def test_input():
    i = dHybridRinput('/Users/keyan/code/data/sims/trace/input/input')
