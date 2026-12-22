"""Run in a separate CPU process. Never modifies the production constants."""
import csv
from pathlib import Path
import sys
import numpy as np
import case
from figures import inputs


def main(out):
    cases=[inputs(m)[0] for m in (False,True)]
    with out.open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['case','cs','vp_pct','vs_pct','rho_pct','vp_min','vp_max','vs_min','vs_max'])
        for cs in np.arange(5.,45.01,.5):
            case.CS=float(cs)
            for name,pair in zip(('layered','marmousi'),cases):
                a,b=map(case.pcs_to_dv,pair)
                change=[100*np.max(abs((b[k]-a[k])/a[k])) for k in case.DV_KEYS]
                writer.writerow([name,cs,*change,a['vp'].min(),a['vp'].max(),
                                 a['vs'].min(),a['vs'].max()])


if __name__=='__main__':
    main(Path(sys.argv[1]))
