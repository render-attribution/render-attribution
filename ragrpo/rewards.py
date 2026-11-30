"""Program rewards (Sec. 3.5).

R_app = ((1 - LPIPS) + F1) / 2 and, for SVG, R_code = ((1 - LPIPS) + F1 + mean(Rel, E)) / 3
over the terms defined for the figure. A program that fails to render gets FLOOR.
"""
import numpy as np

FLOOR = -0.2


def appearance_reward(lpips, f1):
    return 0.5 * ((1 - lpips) + f1)


def code_aware_reward(lpips, f1, rel=None, edit=None):
    ct = [v for v in (rel, edit) if v is not None]
    return ((1 - lpips) + f1 + float(np.mean(ct))) / 3 if ct else 0.5 * ((1 - lpips) + f1)
