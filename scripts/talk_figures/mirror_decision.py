"""Short-focus mirror of configurations 2 and 3, 2" (Edmund #43-543, f = 50.8 mm) or 3" (#43-553, f = 76.2 mm): rings
needed for a 5 sigma Xe 2 bar - air shift of the aerogel ring radius, and the cosmic-ray hours that gives (status talk,
October 2026). Three parts (--parts, default all):

  mc      cosmic-muon Monte Carlo per mirror, air and Xe 2 bar (the same muons and random streams in both gases).
          Muons as studies/cosmic_rates.py: cos^3 zenith through the top counter, momentum from the default spectrum at
          the muon's zenith, weight intensity_above(c)/(I0 c^2), telescope = top and bottom counters, zenith below 26 (2")
          or 16 degrees (3"), well beyond the >= 80 % containment limits. Detector inputs cli.INPUT_DEFAULTS, tile variant
          pore-vac, Rayleigh scattering on, tile light only (no gas ring, window light or muon pad), per-muon velocity.
          Ring selection as cosmic_rates_plots.py: >= 80 % of the unscattered tile light on the board footprint and
          >= NMIN expected unscattered photons on active pads. Per selected ring: Poisson photon count, binary hits at
          the 3.2 mm pad centres and on an ideal 0.8 mm grid, circle fit with free centre (Kasa, two more passes with a
          residual cut), >= MINHITS hits. Output: <data>/mirror_cosmic_<f50|f76>.npz (per-ring arrays <gas>/<field>).
  pseudo  pseudo-experiments from the mc output: M experiments of N rings per gas, drawn with probability ~ weight,
          the ring-radius estimator applied per gas: 'k<x>' = mean within x times the robust spread (1.4826 MAD of the
          air radii with p > 10 GeV/c) around the iterated mean, 'median', 'plain' (plain mean);
          Z = mean(delta)/std(delta), rings for 5 sigma N5 = N (5/Z)^2. Two photon thresholds: >= NMIN = 7 expected
          photons (estimators k1.5 k2 k2.5 k3 k4 median plain) and >= NMIN + 1 (k2 k2.5 k3 median).
          Output: <data>/mirror_pseudo_nmin<7|8>.json ({provenance, rows}), rows (mirror, estimator, N, mean delta [mm], std delta [mm], Z,
          N5, single-ring rms air, single-ring rms Xe [mm]).
  plot    mirror_decision.png in --outdir: left, aerogel-ring rates vs the minimum expected photons per ring for both
          mirrors, air (configuration 2) and Xe 2 bar (configuration 3), from --summary (cosmic_rates_summary.json of
          studies/cosmic_rates_plots.py); right, hours of cosmic rays per gas for 5 sigma: N5 / (rate with >= 7 or >= 8
          photons, mean of air and Xe), bars at the median over the estimators (plain mean excluded), error bars their
          range; per estimator the draw size N closest to its N5.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import talk_common as tc  # noqa: E402
from talk_common import plt  # noqa: E402
import cosmic_rates as cr  # noqa: E402
from xerich import cli, cosmic, muons, provenance, tracer  # noqa: E402
from xerich.cherenkov import beta as beta_of, qe_band, response  # noqa: E402
from xerich.constants import COSMIC_I0, M_MU, MUON_THMAX, PIXEL_PITCH, PIXEL_PITCH_FINE  # noqa: E402
from xerich.layout import Board  # noqa: E402

PARTS = ('mc', 'pseudo', 'plot')
INP = dict(cli.INPUT_DEFAULTS)
NS = 200                 # sampled tile photons per muon
RAW_CHUNK = 5000         # muons sampled per task
NMIN = float(tc.MIN_PHOTONS)   # minimum expected photons of a fitted ring
CUT = {PIXEL_PITCH: 3.0, PIXEL_PITCH_FINE: 1.5}   # residual cut of the second and third fit passes [mm]
MINHITS = 5
SEED = 20261015
# mirror: (R, D) of cosmic_rates.SHORT_F, raw muons, zenith pre-cut [deg]
CFGS = {'f50': dict(mirror=cr.SHORT_F['f50'], nraw=600000, zcut=26.0),
        'f76': dict(mirror=cr.SHORT_F['f76'], nraw=1500000, zcut=16.0)}
GASES = {'air': 0.0, 'xe2': 2.0}
LABEL = {k: '%g", f = %g mm' % (D/25.4, R/2) for k, (R, D) in cr.SHORT_F.items()}   # diameter [inch], focal length
RUNS = {'f50': ('c2_f50_plain', 'c3_f50_xe2_plain'), 'f76': ('c2_f76_plain', 'c3_f76_xe2_plain')}   # cosmic_rates runs: air, Xe 2 bar
# pseudo-experiments: photon threshold -> estimators; draw sizes N per mirror; experiments per (estimator, N); seed
ESTIMATORS = {tc.MIN_PHOTONS: ('k1.5', 'k2', 'k2.5', 'k3', 'k4', 'median', 'plain'),
              tc.MIN_PHOTONS+1: ('k2', 'k2.5', 'k3', 'median')}
DRAWS = {'f50': (800, 1600), 'f76': (400, 800)}
M_PSEUDO = 2000
SEED_PSEUDO = 11
P_CORE = 10.0            # momentum above which the air radii define the robust spread [GeV/c]


# ------------------------------------------------------------------ Monte Carlo
def layout(cfg, P):
    return cr.layout_of(dict(mirror=cfg['mirror'], sensor=cr.SIPM_HALF, P=P, tile=True, variant='pore-vac', rayleigh=True))


def muons_of(cname, ci, n, spec):
    """Muon sample of one task (identical for both gases): directions, entry points, momenta, weights, selection, zenith."""
    cfg = CFGS[cname]; rng = np.random.default_rng([SEED, zlib.crc32(cname.encode()), ci])
    lay = layout(cfg, 0.0)
    u, p0, zen = muons.sample_cos3(rng, n, cr.SIPM_HALF, lay.z_sensor, MUON_THMAX)
    bot = p0+((0.0-lay.z_sensor)/u[:, 2])[:, None]*u
    top = (np.abs(p0[:, 0]) < cr.TOP_HALF)&(np.abs(p0[:, 1]) < cr.TOP_HALF)
    tel = top&(np.abs(bot[:, 0]) < cr.BOT_HALF['mirror'])&(np.abs(bot[:, 1]) < cr.BOT_HALF['mirror'])
    c = np.abs(u[:, 2]); p = spec.sample_p(rng, c); w = spec.intensity_above(c)/(COSMIC_I0*c*c)
    return u, p0, p, w, tel&(zen < cfg['zcut']), zen


def kasa(x, y):
    A = np.stack([x, y, np.ones_like(x)], 1); b = -(x*x+y*y)
    D, E, F = np.linalg.lstsq(A, b, rcond=None)[0]
    cx, cy = -D/2, -E/2
    return cx, cy, np.sqrt(max(cx*cx+cy*cy-F, 0.0))


def fit_ring(hx, hy, cut):
    """Circle fit (Kasa) of the hits, then two passes keeping the hits within cut of the circle: radius, centre, hits."""
    if len(hx) < MINHITS:
        return np.nan, np.nan, np.nan, len(hx)
    cx, cy, r = kasa(hx, hy)
    for _ in range(2):
        m = np.abs(np.hypot(hx-cx, hy-cy)-r) < cut
        if m.sum() < MINHITS:
            return np.nan, np.nan, np.nan, int(m.sum())
        cx, cy, r = kasa(hx[m], hy[m])
    return r, cx, cy, int(m.sum())


def work(task):
    cname, gname, ci = task
    cfg = CFGS[cname]; P = GASES[gname]
    resp = response(INP['response']); band = qe_band(); board = Board(); spec = muons.MuonSpectrum(muons.SPECTRUM_DEFAULT)
    u, p0, p, w, keep, zen = muons_of(cname, ci, RAW_CHUNK, spec)
    idx = np.flatnonzero(keep); U, P0, pk = u[idx], p0[idx], p[idx]; b = beta_of(pk, M_MU)
    rng2 = np.random.default_rng([SEED+1, zlib.crc32(cname.encode()), ci])      # photon stream: the same for both gases
    lay = layout(cfg, P)
    ph = cosmic.emit_batch(lay, rng2, P0, U, b, NS, ('tile',), band, resp)
    M = len(idx)
    n400 = float(lay.tile_index.n(np.atleast_1d(400.0))[0])
    res = dict(w=w[idx], p=pk, zen=zen[idx], fd=np.zeros(M), nexp=np.zeros(M), nexp_all=np.zeros(M), emit_ft=np.zeros(M),
               mirror_ft=np.zeros(M), nhit32=np.zeros(M), nhit08=np.zeros(M), r32=np.full(M, np.nan), r08=np.full(M, np.nan),
               cx32=np.full(M, np.nan), cy32=np.full(M, np.nan), nfit32=np.zeros(M), nfit08=np.zeros(M), ncand=np.array(len(idx)),
               nraw=np.array(RAW_CHUNK), wsum_raw=np.array(0.0), tha=np.arccos(np.minimum(1, 1/(n400*b))), n400=np.array(n400))
    live = ph['w_ft'] > 0
    sel = {k: v[live] for k, v in ph.items()}
    np.add.at(res['emit_ft'], ph['muon'], ph['w_ft'])
    ends = tracer.trace(lay.scene(), sel['p'], sel['d'], sel['lam'], sel['reg'], None, 2, rng=rng2)
    i = ends['i']; mu = sel['muon'][i]; reason = ends['reason']
    wt = ends['w']/ends['wr'] if 'wr' in ends else ends['w']          # geometric weight (mirror reflectivity divided out)
    wg = wt*sel['w_ft'][i]; wq = ends['w']*sel['w_ft'][i]*sel['qe'][i]
    det = reason == tracer.REASONS.index('detected'); uns = ends['cls'] != tracer.CLASSES.index('scattered')
    X, Y = ends['p'][:, 0], ends['p'][:, 1]
    pad = board.pad_index(X, Y); act = det&(pad >= 0)
    ap = reason == tracer.REASONS.index('mirror aperture')
    np.add.at(res['mirror_ft'], mu[ap], wg[ap])
    m_un = uns&(reason < len(tracer.REASONS))                       # unscattered branches ending anywhere (not absorbed by the mirror)
    tot = np.bincount(mu[m_un], wg[m_un], M); dd = np.bincount(mu[det&uns], wg[det&uns], M)
    res['fd'] = np.where(tot > 0, dd/np.maximum(tot, 1e-300), 0.0)
    res['nexp'] = np.bincount(mu[act&uns], wq[act&uns], M)
    lam32 = np.bincount(mu[act], wq[act], M); lam08 = np.bincount(mu[det], wq[det], M)
    cand = np.flatnonzero((res['fd'] >= 0.8)&(res['nexp'] >= NMIN))
    order = np.argsort(mu, kind='stable'); mus = mu[order]; starts = np.searchsorted(mus, np.arange(M+1))
    prng = np.random.default_rng([SEED+2, zlib.crc32(cname.encode()), ci])
    for m in cand:
        j = order[starts[m]:starts[m+1]]
        for pitch, lamtot, okm in ((PIXEL_PITCH, lam32[m], act[j]), (PIXEL_PITCH_FINE, lam08[m], det[j])):
            jj = j[okm]; ww = wq[jj]
            K = prng.poisson(lamtot) if lamtot > 0 else 0
            if K == 0 or ww.sum() <= 0:
                continue
            pick = jj[prng.choice(len(jj), K, p=ww/ww.sum())]
            if pitch == PIXEL_PITCH:
                pd = np.unique(pad[pick]); ix, iy = np.divmod(pd, 2*board.npad)
                hx = board.pad_lo[ix]+board.pad/2; hy = board.pad_lo[iy]+board.pad/2
                r, cx, cy, nf = fit_ring(hx, hy, CUT[PIXEL_PITCH])
                res['nhit32'][m] = len(pd); res['r32'][m] = r; res['cx32'][m] = cx; res['cy32'][m] = cy; res['nfit32'][m] = nf
            else:
                k = np.unique(np.stack([np.floor(X[pick]/pitch), np.floor(Y[pick]/pitch)], 1), axis=0)
                r, cx, cy, nf = fit_ring((k[:, 0]+0.5)*pitch, (k[:, 1]+0.5)*pitch, CUT[PIXEL_PITCH_FINE])
                res['nhit08'][m] = len(k); res['r08'][m] = r; res['nfit08'][m] = nf
    return cname, gname, ci, res


def run_mc(data, nproc):
    t0 = time.time()
    cr._G['inputs'] = INP
    tasks = [(cn, gn, ci) for cn, cfg in CFGS.items() for gn in GASES for ci in range(int(np.ceil(cfg['nraw']/RAW_CHUNK)))]
    tasks.sort(key=lambda t: t[2], reverse=True)
    acc = {}
    with mp.get_context('fork').Pool(nproc) as pool:
        for cn, gn, ci, r in pool.imap_unordered(work, tasks):
            acc.setdefault((cn, gn), {})[ci] = r
    print('mc: %.0f s, %d tasks, %d processes' % (time.time()-t0, len(tasks), nproc), flush=True)
    F = muons.flux_through_square(2*cr.SIPM_HALF*1e-3, MUON_THMAX)*3600
    for cn in CFGS:
        arr = {}
        for gn in GASES:
            parts = [acc[(cn, gn)][ci] for ci in sorted(acc[(cn, gn)])]
            for k in parts[0]:
                arr['%s/%s' % (gn, k)] = (np.array([q[k] for q in parts]) if np.ndim(parts[0][k]) == 0
                                          else np.concatenate([q[k] for q in parts]))
        path = data/('mirror_cosmic_%s.npz' % cn)
        np.savez_compressed(path, F_per_h=F, **arr, **provenance.npz())
        print('wrote', path, flush=True)


# ------------------------------------------------------------------ pseudo-experiments
_DATA = {}


def load_rings(data, nmin):
    out = {}
    for cn in CFGS:
        z = np.load(data/('mirror_cosmic_%s.npz' % cn))
        d = {}
        for g in GASES:
            s = (z[g+'/fd'] >= .8)&(z[g+'/nexp'] >= nmin)
            d[g] = dict(r=z[g+'/r32'][s], w=z[g+'/w'][s], p=z[g+'/p'][s])
        ra = z['air/r32']; sa = (z['air/fd'] >= .8)&(z['air/nexp'] >= NMIN)&np.isfinite(ra)&(z['air/p'] > P_CORE)
        d['core'] = 1.4826*np.median(np.abs(ra[sa]-np.median(ra[sa])))
        out[cn] = d
    return out


def peak_mean(r, half):
    m = np.median(r)
    for _ in range(30):
        k = np.abs(r-m) < half
        m1 = r[k].mean()
        if abs(m1-m) < 1e-7:
            break
        m = m1
    return m1


def estimate(r, kind, core):
    r = r[np.isfinite(r)]
    if kind == 'plain':
        return r.mean()
    if kind == 'median':
        return np.median(r)
    return peak_mean(r, float(kind[1:])*core)


def pseudo_task(a):
    cn, kind, N = a
    d = _DATA[cn]; rng = np.random.default_rng([SEED_PSEUDO, N, sum(map(ord, cn+kind))])
    out = np.empty((M_PSEUDO, 2))
    for i in range(M_PSEUDO):
        for j, g in enumerate(GASES):
            x = d[g]; idx = rng.choice(len(x['r']), N, p=x['w']/x['w'].sum())
            out[i, j] = estimate(x['r'][idx], kind, d['core'])
    dl = out[:, 1]-out[:, 0]
    Z = dl.mean()/dl.std(ddof=1)
    return (cn, kind, N, float(dl.mean()), float(dl.std(ddof=1)), float(Z), float(N*(5/Z)**2),
            float(out[:, 0].std(ddof=1)*np.sqrt(N)), float(out[:, 1].std(ddof=1)*np.sqrt(N)))


def run_pseudo(data, nproc):
    for nmin, kinds in ESTIMATORS.items():
        _DATA.clear(); _DATA.update(load_rings(data, nmin))
        tasks = [(cn, kind, N) for cn in CFGS for kind in kinds for N in DRAWS[cn]]
        with mp.get_context('fork').Pool(nproc) as pool:
            res = pool.map(pseudo_task, tasks, chunksize=1)
        print('>= %d photons: mirror, estimator, N, mean delta, std delta, Z, N5, single-ring rms air, Xe' % nmin)
        for r in res:
            print('  %s %-6s %5d  %.4f  %.4f  %.2f  %7.0f   %.3f %.3f' % r)
        path = data/('mirror_pseudo_nmin%d.json' % nmin)
        json.dump(provenance.with_record({'rows': res}), open(path, 'w'), indent=1)
        print('wrote', path, flush=True)


# ------------------------------------------------------------------ figure
def plot(data, summary, out):
    tc.style({'font.size': 14})
    runs = json.load(open(summary))['runs']

    def curve(r):
        return np.asarray(runs[r]['tile_br']['tel']['nmin_curve'], float)
    COL = {'f50': '#2171b5', 'f76': '#d94801'}

    def hours(nmin):
        rows = json.load(open(data/('mirror_pseudo_nmin%d.json' % nmin)))['rows']
        res = {}
        for m in CFGS:
            rate = np.mean([curve(r)[nmin] for r in RUNS[m]])
            best = {}
            for mm, k, N, *rest in rows:
                if mm != m or k == 'plain':
                    continue          # plain mean: dominated by outliers
                need = rest[3]
                if k not in best or abs(N-need) < abs(best[k][0]-best[k][1]):
                    best[k] = (N, need)
            h = sorted(v[1]/rate for v in best.values())
            res[m] = (np.median(h), h[0], h[-1], rate)
        return res

    K = tc.MIN_PHOTONS
    h7, h8 = hours(K), hours(K+1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={'width_ratios': [1.15, 1]})
    n = np.arange(len(curve(RUNS['f50'][0])))          # photon thresholds of nmin_curve: 0, 1, 2, ...
    for m in CFGS:
        a.plot(n, curve(RUNS[m][0]), color=COL[m], lw=2, label=LABEL[m]+', air')
        a.plot(n, curve(RUNS[m][1]), color=COL[m], lw=2, ls='--', label=LABEL[m]+', Xe 2 bar')
    a.axvline(K, color='grey', ls=':'); a.text(K+0.2, 1.2, '%d photons' % K, color='grey', fontsize=12)
    a.set_xlim(0, 12); a.set_yscale('log'); a.set_ylim(1, 80)
    a.set_xlabel('minimum expected photons per ring'); a.set_ylabel('rings per hour (telescope)')
    a.legend(frameon=False, fontsize=11, loc='lower left')
    for i, h in enumerate((h7, h8)):
        for j, m in enumerate(CFGS):
            med, lo, hi, _ = h[m]
            xx = i+(j-0.5)*0.3
            b.bar(xx, med, 0.28, color=COL[m], alpha=0.85, label=LABEL[m] if i == 0 else None)
            b.errorbar(xx, med, yerr=[[med-lo], [hi-med]], color='k', capsize=4, lw=1.5)
    b.set_xticks(np.arange(2)); b.set_xticklabels(['$\\geq$ %d photons\n(nominal)' % K, '$\\geq$ %d photons\n(about 13 %% less light)' % (K+1)])
    b.set_ylabel('hours of cosmics per gas for 5$\\sigma$'); b.legend(frameon=False, fontsize=12, loc='upper left')
    b.set_title('Xe 2 bar $-$ air shift, %g mm pixels (bars: estimator choice)' % PIXEL_PITCH, fontsize=12)
    fig.tight_layout()
    tc.save(fig, out, 'mirror_decision.png', 200)
    for lab, h in (('>= %d' % K, h7), ('>= %d' % (K+1), h8)):
        print(lab, 'photons: hours (median, min, max over estimators), rate per hour:',
              {m: tuple(round(float(v), 1) for v in h[m]) for m in h})


def main():
    p = tc.parser(__doc__)
    p.add_argument('--parts', default=','.join(PARTS), help='comma-separated parts to run (default %(default)s)')
    p.add_argument('--data', type=Path, default=None, help='directory of the mc and pseudo outputs (default --outdir; the npz are about 50 MB)')
    p.add_argument('--summary', type=Path, default=None,
                   help='cosmic_rates_summary.json of studies/cosmic_rates_plots.py (default <outdir>/cosmic_rates_summary.json)')
    p.add_argument('--nproc', type=int, default=16, help='worker processes (default %(default)s)')
    args = p.parse_args()
    out = tc.outdir(args)
    data = args.data or out
    data.mkdir(parents=True, exist_ok=True)
    parts = args.parts.split(',')
    if 'mc' in parts:
        run_mc(data, args.nproc)
    if 'pseudo' in parts:
        run_pseudo(data, args.nproc)
    if 'plot' in parts:
        plot(data, args.summary or out/'cosmic_rates_summary.json', out)


if __name__ == '__main__':
    main()
