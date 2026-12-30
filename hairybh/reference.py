"""
Reference curves extracted from the pgfplots source of the manuscript (data/manuscript_figures.json),
used by the notebooks to check that the regenerated figures reproduce the published ones.
"""
import json, os
import numpy as np

_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'manuscript_figures.json')


def load():
    with open(_path) as fh:
        return json.load(fh)


def curve(fig, axis, plot):
    """Points (N x 2 array) of plot number `plot` of axis number `axis` of figure `fig`."""
    return np.array(load()[fig][axis]['plots'][plot]['pts'], dtype=float)


def compare(name, x, y, ref, rel=True, log=False, tol=None, fn=None):
    """Interpolate the regenerated curve (x, y) at the manuscript abscissae and report the maximum
    deviation.  The manuscript values carry 4 significant figures, so agreement at the 1e-3 level
    is the expected outcome."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = np.argsort(x); x, y = x[o], y[o]
    xr, yr = ref[:, 0], ref[:, 1]
    m = (xr >= x.min()) & (xr <= x.max())
    if fn is not None:                     # evaluate the exact function at the manuscript abscissae
        yi = np.array([float(fn(v)) for v in xr[m]])
    elif log:
        yi = np.exp(np.interp(np.log(xr[m]), np.log(x), np.log(np.abs(y))))
    else:
        yi = np.interp(xr[m], x, y)
    dev = np.abs(yi - yr[m])/np.abs(yr[m]) if rel else np.abs(yi - yr[m])
    worst = float(np.max(dev)) if dev.size else float('nan')
    msg = '%-40s max %s deviation from manuscript: %.2e (%d points)' % (name, 'relative' if rel else 'absolute', worst, dev.size)
    if tol is not None:
        msg += '   [%s]' % ('OK' if worst < tol else 'CHECK')
    print(msg)
    return worst
