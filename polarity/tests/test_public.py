"""Offline tests. Run python -m unittest discover -s tests -v after installation."""
from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,main
from unittest.mock import patch
import json
import os
import subprocess
import sys
import numpy as np
import papyrus_polarity as pp
from papyrus_polarity import packet,refit,face,demo
from papyrus_polarity.fiber_sign import moments


def fixture():
    z,y,x=np.indices((64,)*3)
    raw=119.+70.*np.sin(.48*y+.22*np.sin(.3*z))+18.*np.cos(.5*x)*np.sin(.25*z)
    return np.rint(raw).astype('u1')


class Tests(TestCase):
    def test_self_contained_viewer(self):
        from base64 import b64encode
        from papyrus_polarity.view import export_html
        x=fixture()
        q=pp.orientation(x,microns=9.)
        with TemporaryDirectory() as td:
            p=Path(td)/'my.html'
            t=export_html(x,9.,p)
            self.assertEqual(t['sha'],sha256(memoryview(x)).hexdigest())
            b=p.read_bytes()
            self.assertEqual(b.count(b64encode(x.tobytes())),1)
            self.assertEqual(b.count(b64encode(q.lattice.tobytes())),1)
            for name in (b'__META__',b'__RAW__',b'__MAP__',b'<script src=',b'fetch('):
                self.assertNotIn(name,b)
            for dst in [p,p.with_suffix('.md')]:
                with self.assertRaises(ValueError):
                    export_html(x,9.,dst)
            self.assertEqual(p.read_bytes(),b)

    def test_incomplete_local_store(self):
        with TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,'Expected an uncompressed'):
                demo.example('PHerc0211',td)

    def test_geometry(self):
        a=fixture()
        a.flags.writeable=False
        t=pp.orientation(a,microns=9.366)
        self.assertTrue(t.has_vote)
        self.assertIn(t.sign,(-1,1))
        self.assertAlmostEqual(np.linalg.norm(t.axis),1.)
        self.assertEqual(t.lattice.shape,(28,)*3)
        self.assertTrue(np.all(t.lattice==t.sign))
        self.assertFalse(t.lattice.flags.writeable)
        self.assertEqual(t.certificate['sha'],sha256(memoryview(t.lattice)).hexdigest())
        self.assertTrue(np.all(t.opposite_weight()==0.))
        json.dumps(t.info(),allow_nan=False)

    def test_no_input_mutation_or_state_carryover(self):
        x=fixture()
        entry=x.copy()
        a=pp.orientation(x,microns=9.)
        y=x.copy()
        y[16:48,16:48,16:48]//=3
        q=pp.orientation(y,microns=9.)
        b=pp.orientation(x,microns=9.)
        self.assertNotEqual(q.strength,a.strength)
        self.assertEqual(a.info(),b.info())
        self.assertTrue(x.flags.writeable)
        np.testing.assert_array_equal(x,entry)
        np.testing.assert_array_equal(x,fixture())
        np.testing.assert_array_equal(a.axis,pp.orientation(np.asfortranarray(x),microns=9.).axis)

    def test_empty(self):
        for edge in (64,128,192,256):
            t=pp.orientation(np.zeros((edge,)*3,'u1'),microns=9.)
            self.assertFalse(t.has_vote)
            self.assertEqual(t.sign,1)
            self.assertEqual(t.strength,0.)
            np.testing.assert_array_equal(t.axis,[0.,1.,0.])
        t=pp.orientation(np.full((64,)*3,97,'u1'),microns=9.)
        self.assertFalse(t.has_vote)

    def test_reversal(self):
        x=fixture()
        r=np.array([0.,1.,0.])
        a,b=(pp.orientation(x,microns=8.64,reference=v) for v in (r,-r))
        self.assertTrue(a.has_vote and b.has_vote)
        self.assertTrue(r.flags.writeable)
        self.assertEqual(a.sign,-b.sign)
        self.assertEqual(a.alignment,-b.alignment)
        np.testing.assert_array_equal(a.axis,b.axis)
        f,_=moments(x)
        g,_=moments(x,reverse=True)
        np.testing.assert_allclose(f,-g,atol=1.e-7)

    def test_reject_types(self):
        for x in [[],np.zeros(64),np.zeros((64,64),'u1'),np.zeros((64,32,64),'u1'),
                  np.zeros((32,)*3,'u1'),np.zeros((65,)*3,'u1'),np.zeros((64,)*3,'u2'),fixture().astype('f')]:
            with self.assertRaises(ValueError):
                pp.orientation(x,microns=9.)

    def test_check_pitch(self):
        x=fixture()
        for m in (0.,float('inf'),float('nan'),-1.,True,None,'9',40.,np.bool_(True)):
            with self.assertRaises(ValueError):
                pp.orientation(x,microns=m)
        pp.orientation(x,microns=2500./64.)
        with self.assertRaises(ValueError):
            pp.orientation(np.zeros((256,)*3,'u1'),microns=9.8)

    def test_invalid_axes(self):
        for b in ('x',[1.,0.],[np.nan,0.,1.],[0.,0.,0.],[1.,1.,0.],[1.,0.,0.,1.],[1j,0,0]):
            with self.assertRaises(ValueError):
                pp.orientation(fixture(),microns=9.,reference=b)

    def test_sampling(self):
        z=np.ones((28,)*3,dtype='i1')
        z[1:]=-1
        o=pp.Orientation(np.array([0.,1.,0.]),1,np.array([0.,1.,0.]),1.,1.,z,256,{'switched':int((z==-1).sum())})
        q=np.array([[19.5,100,100],[23.5,14,18],[27.5,31.5,1],[0.,0.,0.],[255.,255.,255.]])
        np.testing.assert_array_equal(o.opposite_weight(q),[0.,.5,1.,0.,1.])
        with self.assertRaises(ValueError):
            o.opposite_weight(q[:,1:])
        for v in (-.1,256.,float('nan')):
            with self.assertRaises(ValueError):
                o.opposite_weight([[0.,1.,v]])
        u=o.opposite_weight()
        indices=np.array([[0,0,0],[20,120,55],[25,23,100],[255,255,255]])
        np.testing.assert_array_equal(o.opposite_weight(indices),u[tuple(indices.T)])

    def test_zero_energy(self):
        for sign in (-1,1):
            t,b=packet.solve(np.zeros((3,)*3),np.ones((3,)*3),sign)
            self.assertFalse(b['switched'])
            self.assertEqual(b['flow'],0)
            self.assertTrue((t==sign).all())

    def test_brute_force(self):
        rng=np.random.default_rng(12)
        configs=[np.array(a).reshape((2,)*3) for a in product((-1,1),repeat=8)]
        for j in range(5):
            v=rng.uniform(-1,1,size=(2,)*3)
            m=rng.uniform(size=v.shape)
            terms=packet.energy_terms(v,m)
            side,info=packet.exact(v,m)
            cost=min(packet.evaluate(e,terms) for e in configs)
            self.assertEqual(info['flow'],cost)
            self.assertEqual(packet.evaluate(side,terms),cost)
        u=np.ones((10,4,4))
        u[5:]=-1
        a,first=packet.solve(u,np.ones_like(u),1)
        b,second=packet.solve(-u,np.ones_like(u),-1)
        self.assertGreater(first['crossings'],0)
        self.assertEqual(first,second)
        np.testing.assert_array_equal(a,-b)

    def test_invalid_graph(self):
        m=np.ones((4,)*3)
        for v in (2*m,-m,np.full_like(m,np.nan),m[:2]):
            with self.assertRaises(ValueError):
                packet.solve(m,v,1)
        with self.assertRaises(ValueError):
            packet.solve(m,m,0)
        with self.assertRaises(ValueError):
            packet.solve(np.full_like(m,np.inf),m,1)

    def test_fit_table(self):
        root=Path(pp.__file__).parent
        t=json.loads((root/'face-table.json').read_bytes())
        self.assertEqual(len(refit.validate(t)),207)
        bad=deepcopy(t)
        bad['tiles'][0]['start'][2]+=1
        with self.assertRaises(ValueError):
            refit.validate(bad)
        with self.assertRaises(ValueError):
            refit.decode(refit.validate(t)[0],bytes(128**3))

    def test_example_corruption(self):
        with self.assertRaises(ValueError):
            demo.specification('unknown')
        for tag in ('PHerc0211','PHerc0800'):
            r=demo.specification(tag)
            with self.assertRaises(ValueError):
                demo.rebuild(r,lambda k:bytes(3))
            with self.assertRaises(ValueError):
                demo.rebuild(r,lambda k:bytes(128**3))

    def test_damaged_fit(self):
        with TemporaryDirectory() as td:
            src=Path(pp.__file__).with_name('sign-fit.npy')
            b=bytearray(src.read_bytes())
            b[256]^=1
            (Path(td)/src.name).write_bytes(b)
            face.coefficients.cache_clear()
            with patch.object(face,'__file__',str(Path(td)/'face.py')):
                with self.assertRaisesRegex(ValueError,'Incorrect face model'):
                    face.coefficients()
        self.assertEqual(face.coefficients().shape,(90,))

    def test_command(self):
        with TemporaryDirectory() as td:
            p=Path(td)/'cube.npy'
            np.save(p,fixture(),allow_pickle=False)
            dst=p.with_suffix('.npz')
            args=[sys.executable,'-B','-m','papyrus_polarity',str(p),'--microns','9.366','--output',str(dst)]
            env=dict(os.environ,PYTHONPATH=str(Path(pp.__file__).resolve().parent.parent))
            def call(q):
                return subprocess.run(q,cwd=td,env=env,capture_output=True,timeout=60,check=False)
            res=call(args)
            self.assertEqual(res.returncode,0,res.stderr)
            result=json.loads(res.stdout)
            with np.load(dst,allow_pickle=False) as z:
                self.assertEqual(result['sign'],int(z['sign']))
                np.testing.assert_array_equal(z['axis'],result['axis_zyx'])
            before=dst.read_bytes()
            self.assertNotEqual(call(args).returncode,0)
            self.assertEqual(before,dst.read_bytes())
            self.assertNotEqual(call(args[:5]+['--microns','40']).returncode,0)
            bad=Path(td)/'bad.npy'
            bad.write_bytes(b'malformed')
            self.assertNotEqual(call(args[:4]+[str(bad),'--microns','9']).returncode,0)


if __name__=='__main__':
    main()
