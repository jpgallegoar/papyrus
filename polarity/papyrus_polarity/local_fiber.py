"""Orientation from 90 covariances evaluated in a neighborhood of each point in one raw cube."""
import numpy as np
from scipy.fft import rfftn,irfftn,next_fast_len
from scipy.ndimage import map_coordinates
from .fiber_frame import centered,gradients,normalfield,sample

PITCH=8.
SIGMA=96./(2.*np.sqrt(np.pi))


def statistics(ct,weights,reverse=False):
    if not (ct.ndim==3 and ct.dtype==np.uint8 and ct.shape in ((128,)*3,(256,)*3,(64,)*3)
            and weights.shape==(90,) and np.isfinite(weights).all()):
        raise ValueError('One CT cube and 90 coefficients required')
    pts=centered(ct.shape)
    a=ct.astype('f')
    g=gradients(a,pts,2.)
    n,v,u,w,main=normalfield(g,3.)
    if reverse:
        n,u,main=-n,-u,-main
    base=sample(a,pts)
    # Same measurements as the training rows. Contract with the fitted coefficients first.
    gv,gu=[np.einsum('...d,...d->...',g,k)**2 for k in (v,u)]
    texture=[(gv-gu)/(gv+gu+20.)]
    for k in (1.5,3.,6.,9.):
        def energies(d):
            left,right=sample(a,pts-d*k),sample(a,pts+d*k)
            return (left-right)**2,(left+right-2.*base)**2
        for ev,eu in zip(energies(v),energies(u),strict=True):
            texture.append((ev-eu)/(ev+eu+400.))
    tangents=np.stack(texture,-1).reshape(-1,9).astype(float)
    sides=np.stack([np.tanh((sample(a,pts-n*k)-sample(a,pts+n*k))/44.) for k in
                    (1.5,3.,5.,8.,12.)],-1).reshape(-1,5).astype(float)
    size=w.shape[0]//2
    values=[]
    for matrix,weight in zip(weights.reshape(2,9,5),(w,w*np.clip((base-48.)/44.,0.,1.)),strict=True):
        b=tangents@matrix
        c=np.column_stack((np.ones(len(b)),(b*sides).sum(1),b,sides))*weight.reshape(-1,1)
        values.append(c.reshape(size,2,size,2,size,2,12).sum((1,3,5)).transpose(3,0,1,2))
    return np.stack(values),main,pts[0,0,0].astype(float)+2.


def covariance(s):
    if s.shape[:2]!=(2,12):
        raise ValueError('Invalid reduction')
    z=s[:,0]
    # For blank material there is no vote. Never normalize Fourier roundoff.
    keep=z>1.e-7
    den=np.where(keep,z,1.)
    q=s[:,1]/den-(s[:,2:7]*s[:,7:12]).sum(1)/den**2
    return np.where(keep,q,0.).sum(0)


def kernel(coords,main,ratio):
    normal=SIGMA/ratio**(2./3.)
    tangent=SIGMA*ratio**(1./3.)
    d=np.einsum('...j,j->...',coords,main)
    return np.exp(-.5*((coords**2).sum(-1)/tangent**2+d**2*(normal**-2-tangent**-2)))


def transform(sums):
    length=sums.shape[-1]
    k=next_fast_len(2*length-1)
    h=np.arange(k)
    pos=np.where(h<=k//2,h,h-k)*PITCH
    coords=np.stack(np.meshgrid(pos,pos,pos,indexing='ij'),-1)
    spectrum=rfftn(sums,s=(k,)*3,axes=(-3,-2,-1),workers=1)
    return length,coords,spectrum


def reconstruct(f,main,ratio=3.):
    length,coords,spectrum=f
    response=rfftn(kernel(coords,main,ratio),workers=1)
    width=coords.shape[0]
    q=irfftn(spectrum*response[None,None],s=(width,)*3,axes=(-3,-2,-1),workers=1)
    return covariance(q[:,:,:length,:length,:length])


def decision(ct,weights,axis,controls=False):
    sums,main,origin=statistics(ct,weights)
    dot=float(np.dot(main,axis))
    align=1. if dot>=0. else -1.
    f=transform(sums)
    base=float(covariance(sums.sum((-3,-2,-1))))
    one=reconstruct(f,main)
    if not (np.isfinite(one).all() and np.isfinite(dot)):
        raise ValueError('Invalid sign field')
    record=dict(global_score=base,dot=dot,main=main.tolist(),origin=origin.tolist())
    data=dict(local=one*align)
    if controls:
        data['sphere']=reconstruct(f,main,1.)*align
    return data,record


def at(lattice,origin,locations):
    grid=(np.asarray(locations)-origin)/PITCH
    return map_coordinates(lattice,grid.T,order=1,mode='nearest')


def voxel_field(values,origin,edge=256):
    out=np.empty((edge,edge,edge),'f')
    z=np.arange(edge)
    for k in range(0,edge,16):
        q=np.stack(np.meshgrid(z[k:k+16],z,z,indexing='ij'),-1).reshape(-1,3)
        out[k:k+16]=at(values,origin,q).reshape(-1,edge,edge)
    return out
