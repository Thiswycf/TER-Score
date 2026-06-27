import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils_func import *
from thop import profile

def compute_nas_score(model, inputs):
    _, params = profile(model, inputs=(inputs,), verbose=False)
    return params / 1e6
