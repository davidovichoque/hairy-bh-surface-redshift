"""Common matplotlib style for the notebooks."""
import matplotlib as mpl
mpl.rcParams.update({'figure.dpi': 110, 'savefig.dpi': 200, 'font.size': 10, 'axes.grid': True,
                     'grid.alpha': 0.3, 'legend.fontsize': 8, 'lines.linewidth': 1.4})
COLORS = {1.2: 'tab:blue', 1.52: 'tab:red', 1.76: 'tab:purple', 1.8: 'tab:green', 2.52: 'tab:orange'}
