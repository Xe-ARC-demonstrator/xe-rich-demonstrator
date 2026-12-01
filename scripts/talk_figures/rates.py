"""Ring rates of the status talk (October 2026) from --summary (cosmic_rates_summary.json of studies/cosmic_rates_plots.py),
written to --outdir (--only NAME ..., default all). Rates: rings per hour through the telescope (top and bottom counters),
muons from the spectrum at their own velocity, rings with >= 80 % of their light on the sensor ('nmin_curve': rate with at
least k expected FT x response photons per ring, k = 0-60).
  vs_min_photons  rates_vs_min_photons.png: rate vs the minimum expected photons per ring, k = 0-15: gas ring of
                  configurations 1 and 5 (Xe 1-3 bar), aerogel ring of configurations 2 and 3 (both short-focus mirrors,
                  air and Xe 1-3 bar) and of configuration 4 (gaps 30, 50, 70 mm, air and Xe 2 bar); curves end at their last
                  non-zero point
  per_config      rates_per_config.png: rates with >= talk_common.MIN_PHOTONS expected photons: gas rings of
                  configurations 1 and 5 vs pressure; aerogel rings of configurations 2 (air) and 3 (Xe 2 bar) with both
                  mirrors and of configuration 4 at the three gaps (air and Xe 2 bar); prints the bar values
"""
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import talk_common as tc
from talk_common import plt

FIGURES = ('vs_min_photons', 'per_config')


def xe(P):
    return 'xe%g' % P


def fig_vs_min_photons(R, out):
    FS = 14
    tc.style({'font.size': FS})

    def curve(run, o):
        c = np.array(R[run]['%s_br' % o]['tel']['nmin_curve'])
        return np.where(c > 0, c, np.nan)
    NMIN = np.arange(len(curve('c1_xe2', 'gas')))       # photon thresholds of nmin_curve: 0, 1, 2, ...
    CP = {1.0: 'tab:blue', 2.0: 'tab:orange', 3.0: 'tab:green'}
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.45))
    # gas ring: colour = pressure, solid = configuration 1, dashed = configuration 5
    for P, col in CP.items():
        ax[0].plot(NMIN, curve('c1_%s' % xe(P), 'gas'), color=col, lw=2.2)
        ax[0].plot(NMIN, curve('c5_%s_plain_geo' % xe(P), 'gas'), color=col, lw=2.2, ls='--')
    h0 = [Line2D([], [], color=c, lw=2.2, label='Xe %g bar' % P) for P, c in CP.items()] + \
         [Line2D([], [], color='k', lw=2.2, label='config 1'), Line2D([], [], color='k', lw=2.2, ls='--', label='config 5')]
    ax[0].legend(handles=h0, ncol=2, loc='upper center', fontsize=FS, frameon=False, handlelength=1.5, columnspacing=0.8,
                 handletextpad=0.4, labelspacing=0.25, borderaxespad=0.2)
    ax[0].set_title('gas ring\n1 gas only, 5 full set-up', fontsize=FS)
    # aerogel ring with the short-focus mirror: colour = mirror; air (configuration 2) and Xe 1-3 bar (3) overlap
    CM = {'50': ('#7c3aed', '2" mirror'), '76': ('#0e7490', '3" mirror')}
    for k, (col, lab) in CM.items():
        for run in ['c2_f%s_plain' % k] + ['c3_f%s_%s_plain' % (k, xe(P)) for P in (1.0, 2.0, 3.0)]:
            ax[1].plot(NMIN, curve(run, 'tile'), color=col, lw=2.2)
    ax[1].text(0.4, 75, CM['50'][1], color=CM['50'][0], fontsize=FS, va='bottom')
    ax[1].text(0.4, 12, CM['76'][1], color=CM['76'][0], fontsize=FS, va='top')
    ax[1].text(0.4, 0.14, 'air or Xe\n1–3 bar', color='k', fontsize=FS, va='bottom', linespacing=1.1)
    ax[1].set_title('aerogel ring\n2, 3 short-focus mirror', fontsize=FS)
    # proximity focusing: colour = gap; air and Xe 2 bar overlap
    CG = {30: '#b45309', 50: '#be123c', 70: '#6b7280'}
    for gg, col in CG.items():
        for run in ('c4_air_g%d_plain' % gg, 'c4_xe2_g%d_plain' % gg):
            ax[2].plot(NMIN, curve(run, 'tile'), color=col, lw=2.2)
    ax[2].legend(handles=[Line2D([], [], color=c, lw=2.2, label='gap %d mm' % gg) for gg, c in CG.items()], title='air or Xe 2 bar',
                 title_fontsize=FS, loc='lower left', fontsize=FS, frameon=False, handlelength=1.5)
    ax[2].set_title('aerogel ring\n4 proximity focusing', fontsize=FS)
    for a in ax:
        a.set_yscale('log'); a.set_xlim(0, 15); a.grid(alpha=.3); a.tick_params(labelsize=FS)
    ax[0].set_ylim(0.1, 400); ax[1].set_ylim(0.1, 300); ax[2].set_ylim(0.1, None)
    ax[0].set_ylabel('rings per hour', fontsize=FS)
    plt.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.075, 1, 1))
    fig.text(0.5, 0.01, 'minimum expected photons per ring', fontsize=FS, ha='center', va='bottom')
    tc.save(fig, out, 'rates_vs_min_photons.png', 200)


def fig_per_config(R, out):
    FS = 17
    tc.style({'font.size': FS})

    def rate(run, cl):
        return R[run][cl]['tel']['nmin_curve'][tc.MIN_PHOTONS]

    def label(ax, x, v, color='#1f2933'):
        ax.text(x, v, ('%.1f' % v if v < 10 else '%.0f' % v) if v > 0 else '0', ha='center', va='bottom', fontsize=FS, color=color)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.0, 5.4), gridspec_kw=dict(width_ratios=[1.0, 1.35], wspace=0.22))
    # gas rings: configurations 1 and 5 vs pressure
    P = ('1', '2', '3'); w = 0.36; x = np.arange(3)
    for k, (cfg, fmt, col) in enumerate((('1  gas only', 'c1_xe%s', '#2a78d6'), ('5  full set-up', 'c5_xe%s_plain_geo', '#08306b'))):
        v = [rate(fmt % p, 'gas_br') for p in P]
        xs = x + (k-0.5)*w
        a1.bar(xs, v, w*0.92, color=col, label=cfg, zorder=3)
        for xi, vi in zip(xs, v):
            label(a1, xi, vi)
    a1.set_xticks(x); a1.set_xticklabels(['Xe %s bar' % p for p in P])
    a1.set_ylim(0, 9); a1.set_ylabel('rings per hour')
    a1.set_title('gas rings', fontsize=FS+2, loc='left')
    a1.legend(loc='upper left', frameon=False, fontsize=FS-1)
    # aerogel rings: air and Xe 2 bar
    GAPC = {30: '#4a3418', 50: '#7c5a2b', 70: '#b08d5c'}
    groups = [('2  air', [('c2_f50_plain', '#d97706'), ('c2_f76_plain', '#f6c27a')]),
              ('3  Xe 2 bar', [('c3_f50_xe2_plain', '#d97706'), ('c3_f76_xe2_plain', '#f6c27a')]),
              ('4  air', [('c4_air_g%d_plain' % g, GAPC[g]) for g in (30, 50, 70)]),
              ('4  Xe 2 bar', [('c4_xe2_g%d_plain' % g, GAPC[g]) for g in (30, 50, 70)])]
    w = 0.28
    for i, (lab, bars) in enumerate(groups):
        n = len(bars)
        for j, (run, col) in enumerate(bars):
            xi = i + (j-(n-1)/2)*w
            v = rate(run, 'tile_br')
            a2.bar(xi, v, w*0.92, color=col, zorder=3)
            label(a2, xi, v)
    a2.set_xticks(range(len(groups))); a2.set_xticklabels([g[0] for g in groups])
    a2.set_ylim(0, 390); a2.set_ylabel('rings per hour')
    a2.set_title('aerogel rings', fontsize=FS+2, loc='left')
    lm = a2.legend(handles=[Patch(color='#d97706', label='2" mirror'), Patch(color='#f6c27a', label='3" mirror')],
                   loc='upper left', frameon=False, fontsize=FS-1)
    a2.add_artist(lm)
    a2.legend(handles=[Patch(color=GAPC[g], label='%d mm' % g) for g in (30, 50, 70)], title='no mirror, gap', title_fontsize=FS-1,
              loc='upper right', frameon=False, fontsize=FS-1, handlelength=1.2, handletextpad=0.4)
    for a in (a1, a2):
        a.grid(alpha=.3, axis='y', zorder=0); a.spines[['top', 'right']].set_visible(False)
    tc.save(fig, out, 'rates_per_config.png', 200, bbox_inches='tight')
    print('rings per hour with >= %d expected photons:' % tc.MIN_PHOTONS)
    for run in ('c1_xe1', 'c1_xe2', 'c1_xe3', 'c5_xe1_plain_geo', 'c5_xe2_plain_geo', 'c5_xe3_plain_geo'):
        print('  %-22s gas  %.3f' % (run, rate(run, 'gas_br')))
    for _, bars in groups:
        for run, _ in bars:
            print('  %-22s tile %.3f' % (run, rate(run, 'tile_br')))


def main():
    p = tc.parser(__doc__, FIGURES)
    p.add_argument('--summary', type=Path, default=None,
                   help='cosmic_rates_summary.json of studies/cosmic_rates_plots.py (default <outdir>/cosmic_rates_summary.json)')
    args = p.parse_args()
    out = tc.outdir(args)
    R = json.load(open(args.summary or out/'cosmic_rates_summary.json'))['runs']
    for name in tc.selected(args, FIGURES):
        globals()['fig_'+name](R, out)


if __name__ == '__main__':
    main()
