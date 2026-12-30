"""One binary decision per patch from the CT in one cube. No coordinates outside it."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
from scipy.ndimage import map_coordinates

UNIT=4096


def amount(ct):
    if ct.shape!=(256,)*3 or ct.dtype!=np.uint8:
        raise ValueError('One raw 256 cube required')
    curve=np.clip((np.arange(256,dtype=float)-48.)/44.,0.,1.)
    g=ct[16:-16,16:-16,16:-16]
    # Half of 7 = 3.5, hence first center is (19.5,19.5,19.5).
    return curve[g].reshape(28,8,28,8,28,8).mean((1,3,5))


def energy_terms(unary,mass,uniform=False):
    if not (unary.shape==mass.shape and unary.ndim==3 and 1<min(unary.shape)<=max(unary.shape)<=28 and
            np.isfinite(unary).all() and mass.min()>=0 and mass.max()<=1):
        raise ValueError('Invalid unary')
    ids=np.arange(unary.size,dtype='i4').reshape(unary.shape)
    pairs=[]
    for axis in range(3):
        q=ids.swapaxes(0,axis)
        pairs.append((q[:-1].ravel(),q[1:].ravel()))
    a,b=[np.concatenate(x) for x in zip(*pairs,strict=True)]
    w=mass.ravel().astype(float)
    gain=np.rint(np.clip(unary.ravel(),-1.,1.)*w*UNIT).astype('i4')
    fee=np.full(len(a),3*UNIT,'i4') if uniform else np.rint(
        3*UNIT*(.25+.75*np.minimum(w[a],w[b]))).astype('i4')
    return gain,a,b,fee


def evaluate(sign,terms):
    gain,a,b,fee=terms
    s=sign.ravel().astype('i4')
    if s.size!=len(gain) or not (np.abs(s)==1).all():
        raise ValueError('Boolean assignment required')
    return int(np.abs(gain[s*gain<0]).sum()+fee[s[a]!=s[b]].sum())


def exact(unary,mass,uniform=False):
    terms=energy_terms(unary,mass,uniform)
    gain,a,b,fee=terms
    n=len(gain)
    pos=np.flatnonzero(gain>0)
    neg=np.flatnonzero(gain<0)
    cost_p=int(-gain[neg].sum())
    cost_m=int(gain[pos].sum())
    if not cost_p or not cost_m:
        pole=1 if cost_p<=cost_m else -1
        return np.full(unary.shape,pole,dtype='i1'),dict(flow=0,flat=min(cost_p,cost_m),crossings=0)
    src=np.r_[a,b,np.full(len(pos),n,'i4'),neg]
    dst=np.r_[b,a,pos,np.full(len(neg),n+1,'i4')]
    cap=np.r_[fee,fee,gain[pos],-gain[neg]]
    net=csr_matrix((cap,(src,dst)),shape=(n+2,n+2),dtype='i4')
    answer=maximum_flow(net,n,n+1,method='dinic')
    residual=net-answer.flow
    residual.eliminate_zeros()
    reachable=breadth_first_order(residual,n,directed=True,return_predecessors=False)
    side=np.full(n+2,-1,'i1')
    side[reachable]=1
    x=side[:n].reshape(unary.shape)
    flow=int(answer.flow_value)
    if (residual.data<0).any() or side[-1]!=-1 or evaluate(x,terms)!=flow or flow>min(cost_p,cost_m):
        raise ArithmeticError('Invalid cut certificate')
    return x,dict(flow=flow,flat=min(cost_p,cost_m),crossings=int((side[a]!=side[b]).sum()))


def solve(field,mass,global_sign,uniform=False):
    if global_sign not in (-1,1):
        raise ValueError('Unknown reference sign')
    # Map a tied optimum consistently when the chart reverses.
    y,info=exact(global_sign*np.asarray(field,dtype='f'),mass,uniform=uniform)
    if not info['crossings']:
        y.fill(1)
    info['switched']=int((y<0).sum())
    return global_sign*y,info


def positions(sign,global_sign,p):
    if sign.shape!=(28,)*3 or global_sign not in (-1,1):
        raise ValueError('Invalid sign chart')
    y=map_coordinates(sign,((p-19.5)/8.).T,order=1,mode='nearest',output=np.float64)
    return np.where(y==0.,global_sign,np.where(y>0.,1,-1))
