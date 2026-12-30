"""Odd features under normal reversal. Single-cube CT only, Z is the scroll axis."""
import numpy as np
from .fiber_frame import centered,gradients,normalfield,sample


def moments(ct,reverse=False):
    pts=centered(ct.shape)
    a=ct.astype('f')
    g=gradients(a,pts,2.)
    n,v,u,w,main=normalfield(g,3.)
    if reverse:
        n,u,main=-n,-u,-main
    base=sample(a,pts)
    # Every contrast and weight is local to this input, in unmodified CT units.
    gradients_t=[]
    rv,ru=[np.einsum('...d,...d->...',g,k)**2 for k in (v,u)]
    gradients_t.append((rv-ru)/(rv+ru+20.))
    for k in (1.5,3.,6.,9.):
        def energies(d):
            left,right=sample(a,pts-d*k),sample(a,pts+d*k)
            return (left-right)**2,(left+right-2.*base)**2
        for ev,eu in zip(energies(v),energies(u),strict=True):
            gradients_t.append((ev-eu)/(ev+eu+400.))
    a_t=np.stack(gradients_t,-1).reshape(-1,len(gradients_t)).astype(float)
    through=[]
    for k in (1.5,3.,5.,8.,12.):
        delta=sample(a,pts-n*k)-sample(a,pts+n*k)
        through.append(np.tanh(delta/44.))
    axial=np.stack(through,-1).reshape(-1,len(through)).astype(float)
    out=[]
    for weight in (w,w*np.clip((base-48.)/44.,0.,1.)):
        mask=weight.ravel().astype(float)
        mask/=max(1.e-12,float(mask.sum()))
        centered_axial=axial-(axial*mask[:,None]).sum(0)
        out.extend((a_t.T@(centered_axial*mask[:,None])).flatten())
    return np.asarray(out),main


def signed_axis(ct,weights):
    features,n=moments(ct)
    q=float(features@weights)
    return n*(1. if q>=0. else -1.),q
