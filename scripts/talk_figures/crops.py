"""Talk figures (October 2026) cut from the figures of two study drivers, written to --outdir (--only NAME ..., default all):
  summary_strip   summary_strip.png: one simulated event per configuration, the board panel of the event displays of
                  studies/event_displays_plots.py (event_displays_<tag>.png in --event-displays): the vertical muon of
                  configurations 1-4 (configuration 4 at the 50 mm gap), the 8 degree muon of configuration 5, where the gas
                  ring and an aerogel arc share the board
  gas_ring_pixels small_gas_ring_pixels.png: the lower right two panels (the f = 76.2 mm mirror, Edmund #43-553) of
                  short_f_gas_ring.png of studies/short_f_mirrors.py (in --short-f), cut without resampling
The crop boxes are pixel positions in the figures of those drivers at their current layout and resolution; the script
checks the image sizes and stops if they changed.
"""
from pathlib import Path

import numpy as np
from matplotlib.patches import Patch
from PIL import Image, PngImagePlugin

import talk_common as tc
from talk_common import plt
from xerich import provenance

FIGURES = ('summary_strip', 'gas_ring_pixels')
EVENT_SHAPE = (611, 2204)                 # pixel size of event_displays_<tag>.png (rows, columns)
P1 = (455, 860, 95, 515)                  # board panel of the first muon (theta = 0): x0, x1, y0, y1 [pixels]
P3 = (1341, 1746, 95, 515)                # board panel of the third muon, same size and board offset as P1
PANELS = [('c1', P1, '1  gas only'), ('c2', P1, '2  aerogel, air'), ('c3', P1, '3  aerogel, Xe'),
          ('c4_g50', P1, '4  no mirror'), ('c5', P3, '5  full set-up')]
GAS_RING_SHAPE = (1200, 2040)             # pixel size of short_f_gas_ring.png
GAS_RING_BOX = (770, 650, 2010, 1195)     # left, upper, right, lower [pixels]


def fig_summary_strip(args, out):
    FS = 14
    tc.style({'font.size': FS})
    import event_displays_plots as EP
    tc.style({'font.size': FS})                # the import sets the event-display style; start again from the defaults
    fig, ax = plt.subplots(1, 5, figsize=(10.0, 2.55))
    for a, (tag, (x0, x1, y0, y1), lab) in zip(ax, PANELS):
        img = plt.imread(args.event_displays/('event_displays_%s.png' % tag))
        if img.shape[:2] != EVENT_SHAPE:
            raise SystemExit('event_displays_%s.png is %s pixels, the crop boxes are for %s' % (tag, img.shape[:2], EVENT_SHAPE))
        a.imshow(img[y0:y1, x0:x1]); a.set_axis_off(); a.set_title(lab, fontsize=FS, pad=3)
    fig.legend(handles=[Patch(color=EP.C_GAS, label='gas'), Patch(color=EP.C_AERO, label='aerogel'),
                        Patch(color=EP.C_OTH, label='scattered'), Patch(color=EP.C_MU, label='muon')],
               loc='lower center', ncol=4, frameon=False, fontsize=FS, handlelength=1.0, columnspacing=1.2)
    plt.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.14, wspace=0.06)
    tc.save(fig, out, 'summary_strip.png', 220, facecolor='white')


def fig_gas_ring_pixels(args, out):
    src = Image.open(args.short_f/'short_f_gas_ring.png')
    if src.size[::-1] != GAS_RING_SHAPE:
        raise SystemExit('short_f_gas_ring.png is %s pixels, the crop box is for %s' % (src.size[::-1], GAS_RING_SHAPE))
    meta = PngImagePlugin.PngInfo(); meta.add_text('Description', provenance.md_line())
    path = Path(out)/'small_gas_ring_pixels.png'
    src.crop(GAS_RING_BOX).save(path, pnginfo=meta, dpi=src.info.get('dpi', (72, 72)))
    print('wrote', path, np.asarray(Image.open(path)).shape)


def main():
    p = tc.parser(__doc__, FIGURES)
    p.add_argument('--event-displays', type=Path, default=None, help='output directory of studies/event_displays_plots.py (default --outdir)')
    p.add_argument('--short-f', type=Path, default=None, help='output directory of studies/short_f_mirrors.py (default --outdir)')
    args = p.parse_args()
    out = tc.outdir(args)
    args.event_displays = args.event_displays or out
    args.short_f = args.short_f or out
    for name in tc.selected(args, FIGURES):
        globals()['fig_'+name](args, out)


if __name__ == '__main__':
    main()
