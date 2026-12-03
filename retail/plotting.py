"""Shared visual styling and formatting helpers for all analytics notebooks."""
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

NAVY = '#162D4C'
TEAL = '#008080'
CORAL = '#D95F02'
INDIGO = '#4C51BF'
SLATE = '#64748B'
AMBER = '#D97706'
SAGE = '#2A9D8F'
CRIMSON = '#B91C1C'
LIGHT_BG = '#F8FAFC'
GRID_GRAY = '#E2E8F0'

SEGMENT_ORDER = ['Champions', 'Loyalists', 'Promising', 'At-Risk / Dormant']
SEGMENT_COLORS = {
    'Champions': '#007A78',
    'Loyalists': '#2B5B84',
    'Promising': '#D97706',
    'At-Risk / Dormant': '#64748B',
}


def apply_style():
    """Apply clean, publication-grade matplotlib defaults."""
    plt.rcParams.update({
        'figure.dpi': 130,
        'savefig.dpi': 180,
        'savefig.bbox': 'tight',
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'axes.grid.axis': 'y',
        'grid.color': GRID_GRAY,
        'grid.alpha': 0.8,
        'grid.linewidth': 0.6,
        'axes.axisbelow': True,
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.titleweight': 'bold',
        'axes.titlepad': 10,
        'axes.labelsize': 10,
        'axes.labelcolor': '#1E293B',
        'text.color': '#0F172A',
        'xtick.color': '#334155',
        'ytick.color': '#334155',
        'legend.frameon': False,
        'legend.fontsize': 9,
    })


def format_gbp(ax, axis='y', scale=1.0, decimals=0, suffix=''):
    """Format an axis in GBP (£)."""
    def _fmt(val, _pos):
        v = val / scale
        return f'£{v:,.{decimals}f}{suffix}'
    target = ax.yaxis if axis == 'y' else ax.xaxis
    target.set_major_formatter(ticker.FuncFormatter(_fmt))


def format_pct(ax, axis='y', decimals=0):
    """Format a 0-1 fractional axis as percentages."""
    target = ax.yaxis if axis == 'y' else ax.xaxis
    target.set_major_formatter(ticker.PercentFormatter(1.0, decimals=decimals))
