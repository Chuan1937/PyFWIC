"""CPU checks, independent of the OpenCL runtime."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

import campaign
import invert
from case import check_pcs_derivative, layered_models, PCS_KEYS, PCS_LIMITS, PCS_SCALE
from figures import inputs, sections, difference


class Tests(unittest.TestCase):
    def test_models(self):
        for marm in (False,True):
            p,_,initial=inputs(marm)
            self.assertLess(max(check_pcs_derivative(initial).values()),1e-5)
            delta=difference(*p)['sw']
            cols=sections(delta,marm)
            if marm:
                self.assertGreater(cols[0],cols[1])
                self.assertLess(delta[:,cols[0]].min(),0)
                self.assertGreater(delta[:,cols[1]].max(),0)
            else:
                self.assertEqual(cols,[50])
                self.assertAlmostEqual(delta.max(),.125)

    def test_objective(self):
        # Differentiate through the scaled optimizer, including both penalties.
        def quadratic(wave,model,*args):
            return .5*sum(np.sum(v**2) for v in model.values()),model

        def minimize(fun,x,**kw):
            rng=np.random.default_rng(8)
            y=x+rng.normal(size=x.size)*.001
            v=rng.normal(size=x.size)
            loss,g=fun(y)
            h=1.e-6
            fd=(fun(y+h*v)[0]-fun(y-h*v)[0])/(2*h)
            np.testing.assert_allclose(fd,g@v,rtol=1e-6,atol=1e-7)
            return SimpleNamespace(x=y,nit=1,nfev=3,status=0,fun=loss,message='test')

        with tempfile.TemporaryDirectory() as tmp, patch.object(invert,'data_term',quadratic), \
                patch.object(invert,'minimize',minimize):
            init={k:v[:4,:5] for k,v in layered_models()[2].items()}
            for keys in (PCS_KEYS,('sw',)):
                args=(None,[np.ones((20,2))]*2,init,keys,PCS_SCALE,PCS_LIMITS,
                      [10],1,.4,Path(tmp)/keys[0])
                a=invert.run_stage(*args,False,2.,(1.,.1,100.))
                b=invert.run_stage(*args,True,2.,(1.,.1,100.))
                for k in PCS_KEYS:
                    np.testing.assert_array_equal(a[0][k],b[0][k])
                    if k not in keys:
                        np.testing.assert_array_equal(a[1][k],init[k])

    def test_grid(self):
        self.assertEqual(len(set(campaign.grid())),49)


if __name__=='__main__':
    unittest.main()
