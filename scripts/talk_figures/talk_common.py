"""Helpers shared by the talk-figure scripts: the studies/ directory on the import path, the command line, the figure style
and the PNG writer with the provenance record."""
import sys
from pathlib import Path

STUDIES = Path(__file__).resolve().parents[2]/'studies'
if str(STUDIES) not in sys.path:
    sys.path.insert(0, str(STUDIES))      # the study drivers import each other by module name

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.style.core import STYLE_BLACKLIST  # noqa: E402

from xerich import cli, provenance  # noqa: E402

MIN_PHOTONS = 7          # ring selection: at least 7 expected FT x PDE photons per ring (design record section 5)
_EFFECTS_RC = None


def effects_rc():
    """rcParams that studies/sketch_effects.py sets on import (its sketch style), relative to the matplotlib defaults."""
    global _EFFECTS_RC
    if _EFFECTS_RC is None:
        with matplotlib.rc_context():
            matplotlib.rcdefaults()
            base = dict(plt.rcParams)
            import sketch_effects  # noqa: F401
            _EFFECTS_RC = {k: v for k, v in plt.rcParams.items() if k not in STYLE_BLACKLIST and v != base[k]}
    return dict(_EFFECTS_RC)


def sketch_effects():
    """The studies/sketch_effects.py module, imported once through effects_rc (so that its style is still recorded)."""
    effects_rc()
    import sketch_effects as se
    return se


def trigger_angles():
    """Largest muon zenith angles [deg] through the trigger counters of studies/cosmic_rates.py (TOP_HALF at the SiPM
    plane, BOT_HALF['mirror'] at the mirror vertex, f = 203.2 mm apart): in the plane of a counter axis and along the
    counter diagonal."""
    import numpy as np
    import cosmic_rates as cr
    from xerich.constants import MIRROR_D, MIRROR_R
    from xerich.layout import Mirror
    d = (cr.TOP_HALF+cr.BOT_HALF['mirror'])/Mirror(MIRROR_R, MIRROR_D).f
    return float(np.degrees(np.arctan(d))), float(np.degrees(np.arctan(np.sqrt(2)*d)))


def style(rc=None, effects=False):
    """Reset matplotlib to its defaults, then apply the sketch_effects style (effects=True) and rc: every figure of a script
    starts from the same state, whichever figures were drawn before it."""
    eff = effects_rc() if effects else {}
    matplotlib.rcdefaults()
    plt.rcParams.update(eff)
    plt.rcParams.update(rc or {})


def parser(doc, figures=None):
    """Argument parser with --outdir and, given the figure names, --only (default: all)."""
    p = cli.parser(doc)
    if figures:
        p.add_argument('--only', nargs='+', choices=list(figures), default=None, metavar='NAME',
                       help='figures to draw (default all): %s' % ', '.join(figures))
    return p


def outdir(args):
    """Output directory of parsed arguments (cli.outdir: created, arguments recorded for the provenance)."""
    return cli.outdir(args)


def selected(args, figures):
    """Figure names chosen with --only, in the order of figures."""
    only = getattr(args, 'only', None)
    return [f for f in figures if only is None or f in only]


def save(fig, outdir, name, dpi, **kw):
    """Write fig as outdir/name (PNG with the provenance record in its metadata) and close it; returns the path."""
    path = Path(outdir)/name
    fig.savefig(path, dpi=dpi, metadata={'Description': provenance.md_line()}, **kw)
    plt.close(fig)
    print('wrote', path, flush=True)
    return path
