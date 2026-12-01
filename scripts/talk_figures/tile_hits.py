"""Effect of the aerogel tile on the board hits, configuration 5 (status talk, October 2026): Xe at P_REF, plain tile
n = 1.03 1 mm below the board, f = 203.2 mm mirror, the baseline detector inputs (cli.BASELINE), the layout, muon
placement, emission and tracer settings of studies/event_displays.py (5 GeV/c muons through the centre of the telescope
acceptance, pad centres).

Light classes: emission origin (gas, tile) x tracer path class (direct, bottom, top, TIR, multiple, scattered); every branch
with at least one total internal reflection is also flagged (class + 10: tracer.path_class is replaced by path_class_tir
during the trace calls of the Monte Carlo jobs only).
Monte Carlo jobs (fixed numbers of chunks, seeds per chunk; --nproc only sets the parallelism):
  A  vertical muon, Rayleigh scattering on, board reflection (cosmic.board_reflections, class 'other' as the event
     displays): expected photons per pad and class, landing density on a 0.2 mm grid, end reasons, emitted photons
  B  refraction: the same gas photons traced through the tile without scattering and through the layout without tile:
     displacement of the direct branch on the sensor plane, ring-radius histograms, expected photons per pad
  C  zenith 0-80 degrees, muon through the tile centre: fate of the aerogel light (trapped by TIR, scattered, detected)
  D  in-plane muons 0-17 degrees through the telescope acceptance: expected photons per pad of the aerogel classes
Fired pads: P = 1 - exp(-mu) summed over the pads, without the muon's pad; errors by jackknife over the chunks.

Outputs in --outdir: tile_hits.npz (the Monte Carlo; --replot redraws from it), tile_hits_numbers.json and the figures
tile_hits_refraction.png (gas ring with the tile, P(fired) per pad; ring-radius profile with and without the tile),
tile_hits_ghosts.png and tile_hits_aerogel_reflection.png (gas light reflected at the tile faces; aerogel light reflected
at the tile bottom face: P(fired) per pad and landing density), tile_hits_tir.png (aerogel light trapped by total internal
reflection vs muon zenith angle).
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = '1'

import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import LogNorm, Normalize  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

import talk_common as tc  # noqa: E402
from talk_common import plt  # noqa: E402
import event_displays as EL  # noqa: E402
from xerich import cosmic, provenance, tracer  # noqa: E402
from xerich.constants import AEROGEL_N_AIR, MIRROR_D, MIRROR_R, P_REF, PIXEL_PITCH, SENSOR_HALF_2IN  # noqa: E402
from xerich.layout import Aerogel, Mirror, Phase1Layout, Sensor  # noqa: E402
from xerich.media import xenon  # noqa: E402
from xerich.sim import track_segments  # noqa: E402

B = EL.B; BOARD = EL.BOARD; NP = BOARD.npads
DET = tracer.REASONS.index('detected')
NCLS = 6; NKEY = 2*NCLS*2          # origin x class x TIR flag
FINE = 0.2; NF = int(round(2*BOARD.half/FINE))   # landing grid on the footprint [mm]
RBIN = 0.005; NR = int(20/RBIN)    # ring-radius histogram [mm]
DRB = 0.002; NDR = 200             # displacement histogram, -0.2 to 0.2 mm
SEED = 20261015
ZEN_C = np.arange(0.0, 82.0, 2.0)  # zenith angles of job C [deg]
ZEN_D = np.arange(0.0, 18.0, 1.0)  # zenith angles of job D [deg]
NCHUNK = dict(A=48, B=24, C=4, D=8)

_pc = tracer.path_class


def path_class_tir(nb, nt, ntir, nsc=None):
    """tracer.path_class, plus 10 for every branch with a total internal reflection."""
    return (_pc(nb, nt, ntir, nsc)+10*(np.asarray(ntir) > 0)).astype(np.int8)


def flag_tir():
    """Decorator: tracer.path_class replaced by path_class_tir while the decorated job runs (in the worker process)."""
    return mock.patch.object(tracer, 'path_class', path_class_tir)


def key_of(origin, cls):
    return (origin*NCLS+cls % 10)*2+(cls >= 10)


def lay5(scatter=True, tile=True):
    xe = xenon(P_REF)
    m = Mirror(MIRROR_R, MIRROR_D, reflectivity=B['mirror_r']); s = Sensor(SENSOR_HALF_2IN, model=B['sensor_model'])
    if not tile:
        return Phase1Layout(m, s, xe, None)
    return Phase1Layout(m, s, xe, Aerogel(AEROGEL_N_AIR), tile_medium=EL.tile_medium(), tile_scatter=EL.Rayleigh() if scatter else None)


def emit(lay, rng, P0, U, n_per, origins):
    return cosmic.emit_batch(lay, rng, P0[None], U[None], np.full(1, EL.BETA), n_per, origins, response=EL.RESP)


@flag_tir()
def job_A(k):
    lay = lay5(); P0, U, imp = EL.muon('c5', 0.0)
    rng = np.random.default_rng([SEED, 77, 1, k]); rrng = np.random.default_rng([SEED, 77, 2, k])
    ph = emit(lay, rng, P0, U, {'gas': 100000, 'tile': 100000}, ('gas', 'tile'))
    live = ph['w_ft'] > 0; ph = {q: v[live] for q, v in ph.items()}
    scene = lay.scene()
    e = tracer.trace(scene, ph['p'], ph['d'], ph['lam'], ph['reg'], None, 2, rng=rng)
    i = e['i']; key = key_of(ph['origin'][i].astype(int), e['cls'].astype(int))
    w_in = e['w']*ph['w_ft'][i]; a = w_in*ph['qe'][i]
    det = e['reason'] == DET
    pad = BOARD.pad_index(e['p'][:, 0], e['p'][:, 1])
    on = det&(pad >= 0)
    mu = np.bincount(key[on]*NP+pad[on], a[on], NKEY*NP).reshape(NKEY, NP)
    ix = np.clip(((e['p'][:, 0]+BOARD.half)/FINE).astype(int), 0, NF-1); iy = np.clip(((e['p'][:, 1]+BOARD.half)/FINE).astype(int), 0, NF-1)
    fine = np.bincount((key[det]*NF+ix[det])*NF+iy[det], a[det], NKEY*NF*NF).reshape(NKEY, NF, NF)
    fine = fine[[key_of(0, c) for c in (0, 1, 2, 4)]+[key_of(1, 1)]]
    nr = len(tracer.REASONS_ALL)
    fate = np.bincount(key*nr+e['reason'], a, NKEY*nr).reshape(NKEY, nr)
    emitted = np.array([(ph['w_ft']*ph['qe'])[ph['origin'] == o].sum() for o in (0, 1)])
    # board reflection of everything detected on the footprint
    src, pe, le, we = cosmic.board_reflections(scene, rrng, e['p'][det], e['d'][det], ph['lam'][i[det]], w_in[det], B['board_r_spec'], B['board_r_diff'])
    pd = BOARD.pad_index(pe[:, 0], pe[:, 1]); m = pd >= 0
    mu_refl = np.bincount(pd[m], we[m]*EL.RESP(EL.HC/le[m]), NP)
    return dict(mu=mu, fine=fine, fate=fate, emitted=emitted, mu_refl=mu_refl)


@flag_tir()
def job_B(k):
    lt, ln = lay5(scatter=False), lay5(tile=False); P0, U, imp = EL.muon('c5', 0.0)
    rng = np.random.default_rng([SEED, 77, 3, k])
    ph = emit(lt, rng, P0, U, 200000, ('gas',))
    live = ph['w_ft'] > 0; ph = {q: v[live] for q, v in ph.items()}
    res = {}
    pts = {}
    for nm, lay in (('tile', lt), ('notile', ln)):
        reg = ph['reg'] if nm == 'tile' else np.full(len(ph['reg']), -1, np.int16)   # gas photons start in the gas either way
        e = tracer.trace(lay.scene(), ph['p'], ph['d'], ph['lam'], reg, None, 2, rng=rng)
        m = (e['reason'] == DET)&(e['cls'] % 10 == 0)
        i = e['i'][m]; a = e['w'][m]*ph['w_ft'][i]*ph['qe'][i]
        assert len(np.unique(i)) == len(i)
        pad = BOARD.pad_index(e['p'][m, 0], e['p'][m, 1]); on = pad >= 0
        res['mu_'+nm] = np.bincount(pad[on], a[on], NP)
        P = np.full((len(ph['lam']), 2), np.nan); W = np.zeros(len(ph['lam']))
        P[i] = e['p'][m, :2]; W[i] = a
        pts[nm] = (P, W)
    (Pt, Wt), (Pn, Wn) = pts['tile'], pts['notile']
    both = np.isfinite(Pt[:, 0])&np.isfinite(Pn[:, 0])
    c = np.average(Pn[both], axis=0, weights=Wn[both])
    rn = np.linalg.norm(Pn-c, axis=1); rt = np.linalg.norm(Pt-c, axis=1)
    er = (Pn-c)/rn[:, None]
    dr = ((Pt-Pn)*er).sum(1); dt = np.abs(((Pt-Pn)*np.c_[-er[:, 1], er[:, 0]]).sum(1))
    w = Wn[both]
    res['centre'] = c
    res['sum'] = np.array([w.sum(), (w*dr[both]).sum(), (w*dr[both]**2).sum(), (w*dt[both]).sum(), (w*rn[both]).sum(), (w*rt[both]).sum(),
                           np.nansum(Wn), np.nansum(Wt), (w*(BOARD.pad_index(Pt[both, 0], Pt[both, 1]) != BOARD.pad_index(Pn[both, 0], Pn[both, 1]))).sum()])
    res['h_rn'] = np.bincount(np.clip((rn[np.isfinite(rn)]/RBIN).astype(int), 0, NR-1), Wn[np.isfinite(rn)], NR)
    ok = np.isfinite(rt)
    res['h_rt'] = np.bincount(np.clip((rt[ok]/RBIN).astype(int), 0, NR-1), Wt[ok], NR)
    res['h_dr'] = np.bincount(np.clip(((dr[both]+NDR*DRB/2)/DRB).astype(int), 0, NDR-1), w, NDR)
    return res


@flag_tir()
def job_C(args):
    zi, k = args
    zen = ZEN_C[zi]; lay = lay5()
    c, s = np.cos(np.radians(zen)), np.sin(np.radians(zen))
    U = np.array([s, 0.0, -c]); zmid = 0.5*(lay.z_tile_top+lay.z_tile_bottom)
    P0 = np.array([0.0, 0.0, zmid])-U*(lay.z_sensor-zmid)/c
    rng = np.random.default_rng([SEED, 77, 4, zi, k])
    ph = emit(lay, rng, P0, U, 100000, ('tile',))
    live = ph['w_ft'] > 0; ph = {q: v[live] for q, v in ph.items()}
    e = tracer.trace(lay.scene(), ph['p'], ph['d'], ph['lam'], ph['reg'], None, 2, rng=rng)
    i = e['i']; a = e['w']*ph['w_ft'][i]*ph['qe'][i]
    cls = e['cls'].astype(int); tir = cls >= 10; sc = cls % 10 == 5; r = e['reason']
    det = r == DET; onpad = det&(BOARD.pad_index(e['p'][:, 0], e['p'][:, 1]) >= 0)
    nr = len(tracer.REASONS_ALL)
    fate = np.bincount(((cls % 10)*2+tir)*nr+r, a, NCLS*2*nr).reshape(NCLS, 2, nr)
    th = np.degrees(np.arccos(np.abs(ph['d'][:, 2]))); wq = ph['w_ft']*ph['qe']   # photon angle to the tile normal at emission
    hth = np.bincount(np.clip(th.astype(int), 0, 89), wq, 90)
    return zi, dict(emitted=wq.sum(), fate=fate, onpad=np.array([a[onpad&~sc].sum(), a[onpad&sc].sum()]), hth=hth,
                    seg=float(np.sum([b-a_ for a_, b in track_segments(lay, P0, U)['tile']])))


@flag_tir()
def job_D(args):
    zi, k = args
    zen = ZEN_D[zi]; lay = lay5(); mm = EL.muon('c5', zen)
    if mm is None:
        return zi, None
    P0, U, imp = mm
    rng = np.random.default_rng([SEED, 77, 5, zi, k])
    ph = emit(lay, rng, P0, U, 100000, ('tile',))
    live = ph['w_ft'] > 0; ph = {q: v[live] for q, v in ph.items()}
    e = tracer.trace(lay.scene(), ph['p'], ph['d'], ph['lam'], ph['reg'], None, 2, rng=rng)
    i = e['i']; a = e['w']*ph['w_ft'][i]*ph['qe'][i]; cls = e['cls'].astype(int)
    det = e['reason'] == DET; pad = BOARD.pad_index(e['p'][:, 0], e['p'][:, 1]); on = det&(pad >= 0)
    key = (cls % 10)*2+(cls >= 10)
    mu = np.bincount(key[on]*NP+pad[on], a[on], NCLS*2*NP).reshape(NCLS*2, NP)
    mupad = int(BOARD.pad_index(np.array([imp[0]]), np.array([imp[1]]))[0])
    return zi, dict(mu=mu, mupad=mupad)


def run(path, nproc):
    t0 = time.time()
    KA, KB, KC, KD = (NCHUNK[j] for j in 'ABCD')
    with mp.get_context('fork').Pool(nproc) as pool:
        A = pool.map(job_A, range(KA), chunksize=1); print('A done %.0f s' % (time.time()-t0), flush=True)
        Bres = pool.map(job_B, range(KB), chunksize=1); print('B done %.0f s' % (time.time()-t0), flush=True)
        C = pool.map(job_C, [(z, k) for z in range(len(ZEN_C)) for k in range(KC)], chunksize=1); print('C done %.0f s' % (time.time()-t0), flush=True)
        D = pool.map(job_D, [(z, k) for z in range(len(ZEN_D)) for k in range(KD)], chunksize=1); print('D done %.0f s' % (time.time()-t0), flush=True)
    out = {}
    out['A_mu'] = np.stack([r['mu'] for r in A]); out['A_refl'] = np.stack([r['mu_refl'] for r in A])
    out['A_fine'] = np.mean([r['fine'] for r in A], 0); out['A_fate'] = np.stack([r['fate'] for r in A]); out['A_emitted'] = np.stack([r['emitted'] for r in A])
    for q in ('mu_tile', 'mu_notile', 'sum', 'h_rn', 'h_rt', 'h_dr', 'centre'):
        out['B_'+q] = np.stack([r[q] for r in Bres])
    nz = len(ZEN_C)
    out['C_emitted'] = np.zeros((nz, KC)); out['C_fate'] = np.zeros((nz, KC, NCLS, 2, len(tracer.REASONS_ALL)))
    out['C_onpad'] = np.zeros((nz, KC, 2)); out['C_hth'] = np.zeros((nz, 90)); out['C_seg'] = np.zeros(nz)
    cnt = np.zeros(nz, int)
    for zi, r in C:
        k = cnt[zi]; cnt[zi] += 1
        out['C_emitted'][zi, k] = r['emitted']; out['C_fate'][zi, k] = r['fate']; out['C_onpad'][zi, k] = r['onpad']
        out['C_hth'][zi] += r['hth']; out['C_seg'][zi] = r['seg']
    out['D_mu'] = np.zeros((len(ZEN_D), KD, NCLS*2, NP)); out['D_mupad'] = np.full(len(ZEN_D), -1); out['D_ok'] = np.zeros(len(ZEN_D), bool)
    cnt = np.zeros(len(ZEN_D), int)
    for zi, r in D:
        if r is None:
            continue
        out['D_mu'][zi, cnt[zi]] = r['mu']; cnt[zi] += 1; out['D_mupad'][zi] = r['mupad']; out['D_ok'][zi] = True
    out['ZEN_C'] = ZEN_C; out['ZEN_D'] = ZEN_D
    P0, U, imp = EL.muon('c5', 0.0)
    out['mupad0'] = int(BOARD.pad_index(np.array([imp[0]]), np.array([imp[1]]))[0]); out['imp0'] = np.array(imp)
    np.savez_compressed(path, **out, **provenance.npz())
    print('wrote %s, wall %.0f s, %d processes' % (path, time.time()-t0, nproc), flush=True)


# ------------------------------------------------------------------ figures and numbers
def plots(path, outdir):
    INK, MUTED, GRIDC = '#1f2933', '#6b7280', '#d1d5db'
    C_GAS, C_AERO = '#0072B2', '#D55E00'
    tc.style({'font.size': 14, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
              'xtick.color': INK, 'ytick.color': INK})
    D = {k: v for k, v in np.load(path).items() if k != provenance.KEY}
    K = key_of
    MUPAD = int(D['mupad0'])

    def jack(chunks, f):
        """Value of f on the mean over chunks and its jackknife error."""
        n = len(chunks); tot = chunks.sum(0); v = f(tot/n)
        loo = np.array([f((tot-c)/(n-1)) for c in chunks])
        return float(v), float(np.sqrt((n-1)/n*((loo-loo.mean())**2).sum()))

    def npads(mu):
        p = 1-np.exp(-mu); p = p.copy(); p[..., MUPAD] = 0
        return p.sum(-1)

    def pad_rects():
        lo = BOARD.pad_lo; k = np.arange(NP)
        return lo[k//(2*BOARD.npad)], lo[k % (2*BOARD.npad)]

    def pad_map(ax, val, norm, cmap, ring=None, title=None, zero_col='#f3f4f6'):
        x0, y0 = pad_rects(); cm = plt.get_cmap(cmap)
        for k in range(NP):
            if k == MUPAD:
                col = INK
            elif val[k] <= 0 or (isinstance(norm, LogNorm) and val[k] < norm.vmin):
                col = zero_col
            else:
                col = cm(norm(val[k]))
            ax.add_patch(Rectangle((x0[k], y0[k]), BOARD.pad, BOARD.pad, fc=col, ec='none'))
        h = BOARD.half
        for sx in (-1, 1):
            for sy in (-1, 1):
                ax.add_patch(Rectangle((min(0, sx*h), min(0, sy*h)), h, h, fc='none', ec=MUTED, lw=1))
        if ring is not None:
            (cx, cy), r = ring
            ax.add_patch(Circle((cx, cy), r, fc='none', ec=C_GAS, lw=2, ls='--'))
        ax.set_xlim(-h-0.5, h+0.5); ax.set_ylim(-h-0.5, h+0.5); ax.set_aspect('equal')
        ax.set_xlabel('x [mm]'); ax.set_ylabel('y [mm]')
        if title:
            ax.set_title(title, fontsize=14, color=INK, loc='left')
        return ScalarMappable(norm=norm, cmap=cm)

    num = {}
    A = D['A_mu']                           # (chunks, key, pad)
    refl = D['A_refl']
    emitted = D['A_emitted'].mean(0)
    num['emitted_FTxPDE_per_muon'] = {'gas': float(emitted[0]), 'aerogel': float(emitted[1])}
    allmu = np.concatenate([A, refl[:, None]], 1)       # all light including the board reflection
    classes = {
        'gas_direct': [K(0, 0)],
        'gas_ghost_bottom': [K(0, 1)], 'gas_ghost_top': [K(0, 2)], 'gas_ghost_multiple': [K(0, 4)],
        'gas_ghosts_all': [K(0, 1), K(0, 2), K(0, 4)],
        'gas_TIR_any_unscattered': [K(0, c)+1 for c in range(5)],
        'gas_scattered': [K(0, 5), K(0, 5)+1],
        'aerogel_direct': [K(1, 0)], 'aerogel_bottom_reflection': [K(1, 1)], 'aerogel_top': [K(1, 2)], 'aerogel_multiple': [K(1, 4)],
        'aerogel_TIR_any_unscattered': [K(1, c)+1 for c in range(5)],
        'aerogel_scattered': [K(1, 5), K(1, 5)+1],
        'aerogel_scattered_with_TIR': [K(1, 5)+1],
    }
    cl = {}
    for nm, ks in classes.items():
        mu_c = A[:, ks].sum(1)
        tot = allmu.sum(1)
        v, e = jack(mu_c, npads)
        ph, phe = jack(mu_c, lambda m: m.sum())
        both = np.stack([mu_c, tot], 1)            # pads added by this class on top of all other light
        add, adde = jack(both, lambda m: npads(m[1])-npads(m[1]-m[0]))
        cl[nm] = dict(photons_on_pads=ph, photons_err=phe, fired_pads_alone=v, fired_pads_alone_err=e, fired_pads_added=add, fired_pads_added_err=adde)
    v, e = jack(refl, npads); cl['board_reflection'] = dict(fired_pads_alone=v, fired_pads_alone_err=e)
    v, e = jack(allmu.sum(1), npads); cl['all_light'] = dict(fired_pads_alone=v, fired_pads_alone_err=e)
    num['vertical_muon_classes'] = cl
    num['vertical_muon'] = dict(p_GeV=EL.P_MU, impact_mm=D['imp0'].tolist(), muon_pad=MUPAD, chunks=int(A.shape[0]), photons_per_origin_per_chunk=100000,
                                note='fired pads exclude the muon pad; alone = 1-exp(-mu) summed over pads from that class only; '
                                     'added = extra fired pads when the class is added to all other light (incl. board reflection)')
    fate = D['A_fate'].mean(0); R = list(tracer.REASONS_ALL)
    num['landing_fractions'] = {nm: {r: float(fate[K(*kk)][R.index(r)]) for r in ('detected', 'outside sensor', 'mirror aperture', 'tile sides', 'mirror absorption', 'interaction cap')}
                                for nm, kk in (('gas_bottom', (0, 1)), ('gas_top', (0, 2)), ('aerogel_bottom', (1, 1)), ('gas_direct', (0, 0)))}
    # ring of the gas light (reference: no tile)
    Bs = D['B_sum'].sum(0)
    cen = D['B_centre'].mean(0); r_ring = Bs[4]/Bs[0]
    dr = Bs[1]/Bs[0]; dr_rms = np.sqrt(Bs[2]/Bs[0]-dr**2)
    drc = D['B_sum'][:, 1]/D['B_sum'][:, 0]; dr_err = drc.std(ddof=1)/np.sqrt(len(drc))
    ring = ((cen[0], cen[1]), r_ring)
    _m = np.zeros(NP, bool); _m[MUPAD] = True
    dpc = ((1-np.exp(-D['B_mu_tile']))[:, ~_m]-(1-np.exp(-D['B_mu_notile']))[:, ~_m]).sum(1); dpe = dpc.std(ddof=1)/np.sqrt(len(dpc))
    mt = D['B_mu_tile']; mn = D['B_mu_notile']
    pt = 1-np.exp(-mt.mean(0)); pn = 1-np.exp(-mn.mean(0)); pt[MUPAD] = pn[MUPAD] = 0
    dP = pt-pn
    dPerr = np.sqrt(((1-np.exp(-mt))-(1-np.exp(-mn))).var(0, ddof=1)/len(mt)); dPerr[MUPAD] = 0
    gd_full = 1-np.exp(-A[:, K(0, 0)].mean(0)); gd_full[MUPAD] = 0
    num['refraction'] = dict(ring_radius_mm=float(r_ring), ring_centre_mm=cen.tolist(), radial_shift_um=float(1e3*dr), radial_shift_err_um=float(1e3*dr_err),
                             radial_shift_rms_um=float(1e3*dr_rms), tangential_mean_abs_um=float(1e3*Bs[3]/Bs[0]),
                             photon_fraction_changing_pad=float(Bs[8]/Bs[0]),
                             fired_pads_no_tile=float(pn.sum()), fired_pads_tile_no_scatter=float(pt.sum()), fired_pads_tile_with_rayleigh=float(gd_full.sum()),
                             fired_pads_change_refraction=float(pt.sum()-pn.sum()), fired_pads_change_refraction_err=float(dpe),
                             max_abs_dP_per_pad=float(np.abs(dP).max()), max_abs_dP_err=float(dPerr[np.argmax(np.abs(dP))]),
                             gas_photons_on_pads_no_tile=float(mn.sum(1).mean()), gas_photons_on_pads_tile_no_scatter=float(mt.sum(1).mean()),
                             gas_photons_on_pads_tile_rayleigh=float(A[:, K(0, 0)].sum(1).mean()),
                             note='same gas photons traced with the tile (no Rayleigh) and without it; direct branch; radial = along the '
                                  'no-tile hit direction from the ring centre; the tile-with-Rayleigh numbers come from the job-A sample')

    # figure: refraction
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 7.75), gridspec_kw=dict(width_ratios=(1, 1.05)))
    sm = pad_map(a1, gd_full, Normalize(0, 1), 'Blues', ring, 'Gas ring with the tile, P(pad fired)')
    a1.text(0.02, 0.02, 'black: muon pad', transform=a1.transAxes, fontsize=11, color=MUTED)
    a1.text(0.02, 0.97, 'Rayleigh scattering in the tile (not refraction):\n%.2f → %.2f fired pads from the ring' % (pn.sum(), gd_full.sum()),
            transform=a1.transAxes, fontsize=11, color=INK, va='top')
    cb = fig.colorbar(sm, ax=a1, fraction=0.046, pad=0.03); cb.set_label('P(fired) per muon')
    rb = RBIN*4
    hn = D['B_h_rn'].sum(0).reshape(-1, 4).sum(1); ht = D['B_h_rt'].sum(0).reshape(-1, 4).sum(1)
    rc = (np.arange(len(hn))+0.5)*rb; nch = len(D['B_h_rn'])
    sel = (rc > r_ring-1.0)&(rc < r_ring+1.0)
    a2.step(rc[sel], hn[sel]/nch/rb, where='mid', color=MUTED, lw=2, label='without tile')
    a2.step(rc[sel], ht[sel]/nch/rb, where='mid', color=C_GAS, lw=2, label='with tile (refraction)')
    a2.set_xlabel('distance from ring centre [mm]'); a2.set_ylabel('photons per muon per mm')
    a2.set_title('Ring radius profile (%.0f µm bins)' % (1e3*rb), fontsize=14, color=INK, loc='left')
    a2.set_ylim(0, a2.get_ylim()[1]*1.5)
    a2.text(0.03, 0.97, 'radius shift %+.1f µm (rms %.0f µm)' % (1e3*dr, 1e3*dr_rms), transform=a2.transAxes, fontsize=15, color=INK, va='top', fontweight='bold')
    a2.text(0.03, 0.89, '= %.1f %% of the %g mm pad pitch\n%.1f %% of the photons change pad\nfired pads %+.4f ± %.4f (of %.2f)' % (
        100*abs(dr)/PIXEL_PITCH, PIXEL_PITCH, 100*Bs[8]/Bs[0], pt.sum()-pn.sum(), dpe, pn.sum()), transform=a2.transAxes, fontsize=13, color=INK, va='top')
    a2.legend(loc='upper right', frameon=False, fontsize=12, bbox_to_anchor=(1.0, 0.70))
    for s in ('top', 'right'):
        a2.spines[s].set_visible(False)
    fig.suptitle('Refraction of the returning gas light in the tile: invisible at %g mm pads' % PIXEL_PITCH, fontsize=16, color=INK, x=0.02, ha='left')
    fig.tight_layout(); tc.save(fig, outdir, 'tile_hits_refraction.png', 200)

    # figures: reflection classes as pad maps with the landing density
    def refl_fig(name, ks, fine_idx, cmap, title, label):
        mu = A[:, ks].sum(1).mean(0); p = 1-np.exp(-mu); p[MUPAD] = 0
        c = cl[label]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.4, 7.75))
        pos = p[p > 0]; vmax = p.max(); vmin = max(pos.min(), vmax*1e-3) if len(pos) else 1e-9
        sm = pad_map(a1, p, LogNorm(vmin, vmax), cmap, ring, 'P(pad fired) per muon')
        cb = fig.colorbar(sm, ax=a1, fraction=0.046, pad=0.03); cb.set_label('P(fired) per muon')
        f = D['A_fine'][fine_idx].sum(0)/FINE**2
        h = BOARD.half
        fp = f[f > 0]; fv = fp.max()
        im = a2.imshow(np.where(f > 0, f, np.nan).T, origin='lower', extent=(-h, h, -h, h), cmap=cmap, norm=LogNorm(fv*1e-3, fv), interpolation='nearest')
        x0, y0 = pad_rects()
        for k in range(NP):
            a2.add_patch(Rectangle((x0[k], y0[k]), BOARD.pad, BOARD.pad, fc='none', ec=GRIDC, lw=0.5))
        a2.add_patch(Circle(ring[0], ring[1], fc='none', ec=C_GAS, lw=2, ls='--'))
        a2.plot(*D['imp0'], marker='x', color=INK, ms=10, mew=2)
        a2.set_xlim(-h-0.5, h+0.5); a2.set_ylim(-h-0.5, h+0.5); a2.set_aspect('equal'); a2.set_xlabel('x [mm]'); a2.set_ylabel('y [mm]')
        a2.set_title('Where the photons land (%g mm grid)' % FINE, fontsize=14, color=INK, loc='left')
        cb = fig.colorbar(im, ax=a2, fraction=0.046, pad=0.03); cb.set_label('photons per muon per mm²')
        a1.text(0.02, 0.02, 'expected fired pads per muon:\n%.1f$\\times10^{-3}$' % (1e3*c['fired_pads_alone']),
                transform=a1.transAxes, fontsize=14, color=INK, fontweight='bold', va='bottom',
                bbox=dict(fc='white', ec='none', alpha=0.85))
        fig.suptitle(title, fontsize=16, color=INK, x=0.02, ha='left')
        fig.tight_layout(); tc.save(fig, outdir, name, 200)

    refl_fig('tile_hits_aerogel_reflection.png', [K(1, 1)], [4], 'Oranges',
             'Aerogel light reflected at the tile bottom face (vertical muon, %g GeV/c)' % EL.P_MU, 'aerogel_bottom_reflection')
    refl_fig('tile_hits_ghosts.png', [K(0, 1), K(0, 2), K(0, 4)], [1, 2, 3], 'Purples',
             'Gas ghosts: reflections at the tile faces (vertical muon, %g GeV/c)' % EL.P_MU, 'gas_ghosts_all')

    # figure: TIR vs zenith
    Z = D['ZEN_C']; E = D['C_emitted']; F = D['C_fate']        # (zenith, chunk, class, TIR flag, reason)
    trap_un = F[:, :, :5, 1, :].sum((2, 3))/E                  # unscattered branches with a TIR, any fate
    trap_sc = F[:, :, 5, 1, :].sum(2)/E
    sc_all = F[:, :, 5, :, :].sum((2, 3))/E
    sides_un = F[:, :, :5, :, R.index('tile sides')].sum((2, 3))/E      # unscattered light absorbed on the tile side faces

    def m(x):
        return x.mean(1)

    def s(x):
        return x.std(1, ddof=1)/np.sqrt(x.shape[1])
    lam = np.linspace(260, 600, 50)
    n_a = EL.tile_medium().n(lam); n_g = xenon(P_REF).n(lam)
    thc = np.degrees(np.arccos(1/(EL.BETA*n_a))); thcrit = np.degrees(np.arcsin(n_g/n_a))
    onset = float(np.min(thcrit-thc)); onset400 = float(np.interp(400, lam, thcrit-thc))
    hth = D['C_hth']; cr = float(np.interp(400, lam, thcrit)); edges = np.arange(91.0)
    geo = np.array([(h_*np.clip(edges[1:]-np.maximum(edges[:-1], cr), 0, 1)).sum()/h_.sum() for h_ in hth])
    num['tir'] = dict(zenith_deg=Z.tolist(), geometric_fraction_beyond_critical_infinite_tile=geo.tolist(),
                      unscattered_on_tile_sides=m(sides_un).tolist(), trapped_unscattered=m(trap_un).tolist(), trapped_unscattered_err=s(trap_un).tolist(),
                      scattered_and_trapped=m(trap_sc).tolist(), scattered_and_trapped_err=s(trap_sc).tolist(), scattered=m(sc_all).tolist(),
                      onset_zenith_deg_min_over_band=onset, onset_zenith_deg_400nm=onset400,
                      critical_angle_deg_400nm=float(np.interp(400, lam, thcrit)), cherenkov_angle_deg_400nm=float(np.interp(400, lam, thc)),
                      note='muon through the tile centre (mid-depth), azimuth 0; fractions of the emitted FT x PDE aerogel photons; '
                           'TIR depends on the zenith only (laterally uniform slab), so the diagonal acceptance adds nothing')
    ZD = D['ZEN_D']; ok = D['D_ok']; Dm = D['D_mu']
    acc = []
    for zi in np.flatnonzero(ok):
        mp_ = int(D['D_mupad'][zi])

        def fp(mu, mp_=mp_):
            p = 1-np.exp(-mu); p[..., mp_] = 0
            return p.sum(-1)
        un = Dm[zi][:, :10].sum(1); tirk = Dm[zi][:, 1:10:2].sum(1); sc_ = Dm[zi][:, 10:].sum(1)
        a_, ae = jack(un, fp); t_, te = jack(tirk, fp); s_, se_ = jack(sc_, fp)
        acc.append(dict(zenith=float(ZD[zi]), aerogel_unscattered_fired=a_, err=ae, tir_class_fired=t_, tir_err=te, scattered_fired=s_, scattered_err=se_))
    num['tir']['in_acceptance_inplane'] = acc

    th_axis, th_diag = tc.trigger_angles()                       # trigger acceptance: in plane, along the diagonal [deg]
    trapped_below = float(m(trap_un)[Z < onset400].max())       # Cherenkov light trapped by TIR below the onset angle
    fig, ax = plt.subplots(figsize=(9.5, 6.6))
    ax.axvspan(0, th_axis, color='#e5e7eb', lw=0); ax.axvspan(th_axis, th_diag, color='#f3f4f6', lw=0)
    ax.text(1, 0.9, 'trigger\nacceptance', fontsize=12, color=MUTED, va='top', transform=ax.get_xaxis_transform())
    ax.axvline(onset400, color=MUTED, ls=':', lw=1.5)
    ax.text(onset400-1, 0.03, r'$\theta_{crit}-\theta_C$ = %.0f°' % onset400, rotation=90, fontsize=12, color=MUTED, ha='right', va='bottom', transform=ax.get_xaxis_transform())
    ax.plot(Z, geo, color=MUTED, lw=1.5, ls=':', label='beyond the critical angle (infinite tile)')
    ax.errorbar(Z, m(sides_un), s(sides_un), color=C_AERO, lw=1.5, marker='^', ms=5, alpha=0.6, label='lost on the tile sides (%g cm tile: TIR or grazing)' % (2*lay5().tile.half/10))
    ax.errorbar(Z, m(trap_un), s(trap_un), color=C_AERO, lw=2, marker='o', ms=6, label='Cherenkov light trapped by TIR')
    ax.errorbar(Z, m(trap_sc), s(trap_sc), color='#7c3aed', lw=2, marker='s', ms=6, ls='--', label='Rayleigh-scattered, then trapped')
    ax.set_xlabel('muon zenith angle [deg]'); ax.set_ylabel('fraction of the aerogel photons')
    ax.set_xlim(0, 81); ax.set_ylim(0, 0.68)
    ax.legend(loc='upper left', bbox_to_anchor=(0.22, 1.0), frameon=False, fontsize=12)
    mx = max(a['tir_class_fired'] for a in acc)
    ax.text(0.24, 0.62, 'Cherenkov light trapped below %.0f°: %s\nTIR-class fired pads in acceptance: %s\n(scattered light trapped: %.1f %%)'
            % (onset400, '0' if trapped_below == 0 else '%.0e' % trapped_below, '0' if mx == 0 else '%.0e' % mx,
               100*m(trap_sc)[Z <= th_diag].mean()),
            transform=ax.transAxes, fontsize=14, color=INK, fontweight='bold', va='top')
    for s_ in ('top', 'right'):
        ax.spines[s_].set_visible(False)
    ax.set_title('Total internal reflection of aerogel light in the tile', fontsize=16, color=INK, loc='left')
    fig.tight_layout(); tc.save(fig, outdir, 'tile_hits_tir.png', 200)

    jp = Path(outdir)/'tile_hits_numbers.json'
    json.dump(provenance.with_record(num), open(jp, 'w'), indent=1)
    print('wrote', jp)
    print('refraction:', json.dumps(num['refraction'], indent=1))
    for k, v in cl.items():
        print('%-30s photons %.3e  alone %.3e +- %.1e  added %.3e +- %.1e' % (k, v.get('photons_on_pads', np.nan), v['fired_pads_alone'], v['fired_pads_alone_err'],
                                                                               v.get('fired_pads_added', np.nan), v.get('fired_pads_added_err', np.nan)))
    print('TIR onset %.1f deg (400 nm), %.1f deg (minimum over the band)' % (onset400, onset))


def main():
    p = tc.parser(__doc__)
    p.add_argument('--nproc', type=int, default=8, help='worker processes (default %(default)s)')
    p.add_argument('--replot', action='store_true', help='redraw from --input without the Monte Carlo')
    p.add_argument('--input', type=Path, default=None, help='Monte Carlo file to write or, with --replot, to read (default <outdir>/tile_hits.npz)')
    args = p.parse_args()
    out = tc.outdir(args)
    path = args.input or out/'tile_hits.npz'
    if not args.replot:
        run(path, args.nproc)
    plots(path, out)


if __name__ == '__main__':
    main()
