"""Mardan et al. (2023), Figs. 2–14. Arrays are SI until display."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from case import (PCS_KEYS, DV_KEYS, PCS_LIMITS, DV_LIMITS, smooth_model,
                  load_models, layered_models, pcs_to_dv, check_pcs_derivative)
from indirect import fit_pcs
from results import difference

KEYS = PCS_KEYS + DV_KEYS
SYMBOL = (r'\phi', 'C', 'S_w', 'V_P', 'V_S', r'\rho')
UNIT = ('', '', '', ' (km/s)', ' (km/s)', r' (g/cm$^3$)')
# Keep printed precision, including the asymmetric density and velocity bars.
BASE = ('0.1:0.3 0.05:0.15 0.2:0.8 1.92:3.11 1.17:1.75 2.03:2.51',
        '0.14:0.57 0.0:0.13 0.5:1.0 1.79:2.97 0.69:1.56 1.70:2.47')
DELTA = ('-0.1:0.1 -0.1:0.1 0.0:0.125 0.0:0.07 -0.01:0.0 0.0:0.02',
         '-0.1:0.1 -0.1:0.1 -0.2:0.2 -0.1:0.11 -0.02:0.02 -0.08:0.07')
PERCENT = ('-0.1:0.1 -0.1:0.1 0.0:25.0 0.0:3.0 -0.4:0.0 0.0:0.8',
           '-0.1:0.1 -0.1:0.1 0.0:40.0 0.0:6.2 0.0:2.31 0.0:4.46')
RATIO = {2:1677/1800, 3:1592/1800, 4:1133/1800, 5:2274/3600,
         6:1485/1600, 7:1051/1600, 8:1128/1600, 9:1108/1800,
         10:1121/1800, 11:740/1800, 12:740/1800, 13:1277/1800, 14:2083/1800}
plt.rcParams.update({'font.size': 10, 'font.family':'DejaVu Sans',
                     'mathtext.fontset':'dejavusans', 'axes.linewidth':1})


def display(model):
    return {k: np.asarray(v, float) / (1000 if k in DV_KEYS else 1)
            for k, v in model.items()}


def read(root, name, prefix, keys):
    with np.load(root / name) as z:
        return {k:z[prefix+'_'+k] for k in keys}


def rms(a):
    return float(np.sqrt(np.mean(np.square(a, dtype=float))))


def sections(sw, marm):
    if not marm:
        return [50]
    # A1 is the decreasing right reservoir, A2 the increasing left one.
    return [int(np.median(np.where(mask)[1])) for mask in (sw < 0, sw > 0)]


def inputs(marm, sigma=11):
    if not marm:
        return layered_models()
    p, d, _ = load_models('pcs')
    return p, d, smooth_model(p[0], sigma, PCS_LIMITS)


class Paper:
    def __init__(self, out, marm, truth):
        self.out = out
        out.mkdir(exist_ok=True, parents=True)
        self.m = int(marm)
        self.x, self.z = (1.13, .47) if marm else (1, 1)
        self.truth = truth
        self.lines = sections(truth['sw'], marm)
        self.audit = {'columns': self.lines, 'panels': {}}

    def save(self, fig, n):
        for suffix in ('png', 'pdf'):
            fig.savefig(self.out / f'Fig{n:02}.{suffix}', dpi=300)
        plt.close(fig)

    def maps(self, n, rows):
        fig = plt.figure(figsize=(8, 8*RATIO[n]))
        count = len(rows)
        bottom = .066 if count > 2 else .095
        step = (1-bottom)/count
        for r, (name, values, start, kind) in enumerate(rows):
            side = kind == 'side'
            for c in range(3):
                i = c + start
                letter = chr(97+r*3+c)
                arr = values[KEYS[i]]
                if not np.isfinite(arr).all():
                    raise ValueError(f'Nonfinite Fig {n}{letter}')
                title = '$' + (r'\Delta ' if kind != 'base' else '') + SYMBOL[i] + '$'
                if kind == 'base':
                    title += UNIT[i]
                table = BASE if kind == 'base' else PERCENT if kind == 'pct' else DELTA
                labels = table[self.m].split()[i].split(':')
                lo, hi = map(float, labels)
                self.audit['panels'][f'{n}{letter}'] = dict(
                    min=float(arr.min()), max=float(arr.max()), limits=[lo,hi],
                    clipped_fraction=float(np.mean((arr < lo-1e-7) | (arr > hi+1e-7))))
                width = .246 if n in (2,3,9,10) else .268
                left = .058 + c*(.321 if width < .25 else .317)
                y = bottom + (count-1-r)*step
                top = y + step - (.077 if count == 2 else .059)
                if n in (2,3,9,10) and r > 0:
                    top += .024
                ax = fig.add_axes([left,y,width,top-y])
                depth = .48 if n == 12 else self.z
                im = ax.imshow(arr, extent=(0,self.x,depth,0), cmap='jet', aspect='auto',
                               interpolation='nearest', vmin=lo, vmax=hi)
                ax.set_xticks([0,self.x], labels=["0",str(self.x)]) if r == count-1 else ax.set_xticks([])
                ax.set_yticks([0,depth], labels=["0",str(depth)]) if c == 0 else ax.set_yticks([])
                ax.tick_params(length=2, labelsize=9)
                if c == 0:
                    ax.set_ylabel('$Z$ (km)', labelpad=1)
                if r == count-1:
                    ax.set_xlabel('$X$ (km)', labelpad=-2)
                ax.text(-.035,1.005,f'({letter})',transform=ax.transAxes,va='bottom',weight='bold')
                ax.text(1.01,1.005,title if side or kind=='pct' else name,
                        transform=ax.transAxes,ha='right',va='bottom')
                if side:
                    bars = [(im,labels,0,.42 if not self.m else .45)]
                    if not self.m:
                        pct = PERCENT[0].split()[i].split(':')
                        sm = plt.cm.ScalarMappable(norm=Normalize(*map(float,pct)),cmap='jet')
                        bars.append((sm,pct,.57,.42))
                    for obj, ticks, pos, h in bars:
                        ca = ax.inset_axes([1.025,pos,.028,h])
                        cb = fig.colorbar(obj,cax=ca,ticks=list(map(float,ticks)))
                        cb.ax.set_yticklabels(ticks,fontsize=7)
                        cb.ax.tick_params(length=2,pad=1)
                        if pos:
                            ca.set_ylabel('%',labelpad=-9,rotation=90)
                elif r == 0 or n not in (2,3,9,10):
                    ca = fig.add_axes([left+.15*width, top+.008, .69*width,.009])
                    cb = fig.colorbar(im,cax=ca,orientation='horizontal',ticks=[lo,hi])
                    cb.ax.xaxis.tick_top()
                    cb.ax.set_xticklabels(labels,fontsize=8)
                    cb.ax.tick_params(length=2,pad=1)
                    ca.text(.5,1.3,'%' if kind=='pct' else title,ha='center',va='bottom',
                            transform=ca.transAxes,fontsize=9)
                if n in (2,9) and side and i == 2:
                    for j,col in enumerate(self.lines):
                        x = col*(.005 if self.m else .01)
                        ax.axvline(x,color='k',ls='-.' if self.m else '--',lw=.85)
                        if self.m:
                            ax.annotate(f'$A_{j+1}$',(x,.31), (x+(.12 if not j else -.2),.4),
                                        arrowprops=dict(arrowstyle='->',lw=.8))
        self.save(fig,n)

    def curves(self,n,models):
        fig, axes = plt.subplots(3 if n==14 else 2,3,figsize=(8,8*RATIO[n]))
        fig.subplots_adjust(left=.079,right=.975,bottom=.096 if n!=14 else .063,
                            top=.965,hspace=.34 if n!=14 else .26,wspace=.15)
        if n==14:
            axes[0,0].axis('off')
            panels = [(2,0),(2,1)]+[(i,j) for j in (0,1) for i in (3,4,5)]
        else:
            panels = [(i,0) for i in range(6)]
        for a,(i,j) in enumerate(panels):
            ax = axes.flat[a+int(n==14)]
            ax.set_title('('+chr(97+a)+')',loc='left',weight='bold',pad=2,fontsize=10)
            col = self.lines[j]
            k = KEYS[i]
            ref = models[0][k][:,col]
            z = np.arange(len(ref))*(.005 if self.m else .01)
            for model,label,style in zip(models,('True','M₀','Est.') if n==5 else ('True','PCS','DV'),
                                         ('k-','k:','k--') if n==5 else ('k-','--','r:')):
                curve = model[k][:,col]
                if n!=5 and label!='True':
                    label += f' (RMSE: {rms(curve-ref):.3f})'
                kwargs = {'color':'#146c85'} if style=='--' else {}
                ax.plot(curve,z,style,label=label,lw=1.65,**kwargs)
            ax.set_ylim(self.z,0)
            ax.grid(color='.65',lw=.75)
            ax.tick_params(labelsize=9)
            if (a+int(n==14))%3==0 or (n==14 and a==0):
                ax.set_ylabel('$Z$ (km)',labelpad=0)
            else:
                ax.tick_params(labelleft=False)
            if n!=14 or a in (0,1,5,6,7):
                ax.set_xlabel('$'+SYMBOL[i]+'$'+UNIT[i],labelpad=1)
            if n==14 and a==0:
                axes[0,0].legend(*ax.get_legend_handles_labels(),loc='center',fontsize=9)
            elif (n==5 and a in (1,4)) or (n==8 and a in (2,4)):
                ax.legend(loc=('lower right' if a==2 else 'lower left') if n==8 else 'best',
                          fontsize=8,frameon=True,framealpha=.88)
            if n==8 and i<2:
                ax.set_xlim(-.055,.055)
        self.save(fig,n)


def render(out, marm, root=None, sigma=11, metrics_only=False):
    p,d,init = inputs(marm,sigma)
    initial_d = smooth_model(d[0],sigma,DV_LIMITS) if marm else pcs_to_dv(init)
    if root:
        def get(prefix, keys, file='models.npz'):
            return read(root,file,prefix,keys)
        p = [get('pcs_'+t, PCS_KEYS) for t in ('bl','ml')]
        d = [get('dv_'+t, DV_KEYS) for t in ('bl','ml')]
        init,initial_d = get('initial_pcs',PCS_KEYS),get('initial_dv',DV_KEYS)
    bl,ml = [display({**a,**b}) for a,b in zip(p,d)]
    m0 = display({**init,**initial_d})
    true = difference(bl,ml)
    paper = Paper(out,marm,true)
    audit = paper.audit
    audit['chain_error'] = check_pcs_derivative(init)
    pct = {k:np.divide(100*abs(true[k]),abs(bl[k]),out=np.zeros_like(bl[k]),
                       where=bl[k]!=0) for k in KEYS}
    audit['max_percent'] = {k:float(v.max()) for k,v in pct.items()}
    if not metrics_only:
        for i in (0,3):
            paper.maps((9 if marm else 2)+i//3,
                       [('BL',bl,i,'base'),('ML',ml,i,'base'),('$M_0$',m0,i,'base'),
                        ('',true,i,'side')])
        if marm:
            paper.maps(11,[('',pct,i,'pct') for i in (0,3)])
    if root:
        base = get('bl',PCS_KEYS,'pcs_baseline/final.npz')
        est = display({**base,**pcs_to_dv(base)})
        audit['baseline_nrmse'] = {
            k:rms(est[k]-bl[k])/float(np.ptp(bl[k])) for k in KEYS if np.ptp(bl[k])>0}
        dv = [get(t,DV_KEYS,'dv_sim/final.npz') for t in ('bl','ml')]
        pcs = [get(t,PCS_KEYS,'pcs_sim/final.npz') for t in ('bl','ml')]
        b = fit_pcs(dv[0],init,PCS_KEYS)
        m = fit_pcs(dv[1],b,('sw',))
        indirect = display({**difference(b,m),**difference(*dv)})
        direct = display({**difference(*pcs),**difference(*map(pcs_to_dv,pcs))})
        masks = {'all':np.ones_like(true['sw'],bool),'outside':true['sw']==0,
                 'reservoir':true['sw']!=0,'increase':true['sw']>0,'decrease':true['sw']<0}
        for j,col in enumerate(paper.lines):
            masks[f'line{j+1}'] = (slice(None),col)
        audit['rmse'] = {}
        methods = {'DV':indirect,'PCS':direct}
        if not marm:
            free = difference(b,fit_pcs(dv[1],init,PCS_KEYS))
            methods['DV_free'] = free
        for name,model in methods.items():
            audit['rmse'][name] = {
                k:{area:rms((v-true[k])[mask]) for area,mask in masks.items() if v[mask].size}
                for k,v in model.items()}
        if not metrics_only:
            paper.maps(12 if marm else 4,[('BL',est,i,'base') for i in (0,3)])
            rock = [('DV',indirect,0,'delta'),('PCS',direct,0,'delta')]
            elastic = [('DV',indirect,3,'delta'),('PCS',direct,3,'delta')]
            if marm:
                paper.maps(13,rock+elastic)
            else:
                paper.curves(5,[bl,m0,est])
                paper.maps(6,[('DV',free,0,'delta')]+rock)
                paper.maps(7,elastic)
            paper.curves(14 if marm else 8,[true,direct,indirect])
    (out/'audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False))
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--run',type=Path,help='Complete single or combined run')
    parser.add_argument('--marm',action='store_true')
    parser.add_argument('--sigma',type=float,default=11)
    args = parser.parse_args()
    render(args.out,args.marm,args.run,args.sigma)
