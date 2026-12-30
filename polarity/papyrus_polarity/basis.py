import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates


def check(value,reason):
    if not value:
        raise ValueError(reason)


def unit(v):
    norm = np.linalg.norm(v)
    check(np.isfinite(norm) and norm>1.e-6,"Degenerate axis")
    return v/norm


def frame(axis):
    b = unit(np.asarray(axis,dtype=float))
    v = np.array([1.,0.,0.])
    if abs(b@v)>.999999:
        v = np.array([0.,1.,0.])
    v = unit(v-b*(b@v))
    u = unit(np.cross(v,b))
    return dict(n_bar=b,e_v=v,e_u=u)


def sampled_gradients(a,pitch,sigma):
    """Separable Gaussian derivatives on a coarse grid with native voxel units."""
    from scipy.ndimage import correlate1d
    check(pitch==4 and .8<=sigma<=3.,"Unsupported kernel")
    radius = int(np.ceil(3.5*sigma))
    t = np.arange(-radius,radius,dtype=float)+.5
    smooth = np.exp(-.5*(t/sigma)**2)
    smooth /= smooth.sum()
    derivative = (t*smooth)/np.sum(t**2*smooth)
    def convolve(x,axis,d):
        y = correlate1d(x,derivative if d else smooth,axis=axis,mode="reflect",output=np.float32)
        return np.take(y,np.arange(pitch//2,y.shape[axis],pitch),axis=axis)
    x = convolve(a,2,False)
    y = convolve(x,1,False)
    return [convolve(y,0,True),convolve(convolve(x,1,True),0,False),
            convolve(convolve(convolve(a,2,True),1,False),0,False)]


def tensors(a,pitch=4,sigma=None):
    check(a.ndim==3 and min(a.shape)>=32 and max(a.shape)<=256 and
          all(n%pitch==0 for n in a.shape) and a.dtype==np.uint8,"Bad native crop")
    xyz = np.stack(np.meshgrid(*[np.arange((pitch-1)/2,n,pitch,dtype=np.float32) for n in a.shape],indexing="ij"))
    def sample(shift):
        return map_coordinates(a,xyz+shift[:,None,None,None],order=1,output=np.float32,mode="nearest",prefilter=False)
    g = ([(sample(t)-sample(-t))/4. for t in np.eye(3,dtype=np.float32)*2.]
         if sigma is None else sampled_gradients(a,pitch,sigma))
    shape = xyz.shape[1:]
    structure = np.empty((*shape,3,3),np.float32)
    for j in range(3):
        for k in range(j+1):
            structure[...,j,k] = structure[...,k,j] = gaussian_filter(g[j]*g[k],2.5,mode="reflect")
    local,vec = np.linalg.eigh(structure)
    n = vec[...,-1].astype(float)
    strength = local[...,2]
    confidence = np.maximum(strength-local[...,1],0.)/np.maximum(strength,1.e-6)
    # Reduce the leverage of very bright minerals and suppress low-signal cavities.
    activity = strength/np.maximum(strength+.25*float(strength.mean()),1.e-6)
    weight = confidence.astype(float)**2*activity
    if float(weight.sum())<=1.e-9:
        return frame([0.,1.,0.]),np.broadcast_to([0.,1.,0.],n.shape),np.zeros(shape)
    matrix = np.einsum("ni,nj,n->ij",n.reshape(-1,3),n.reshape(-1,3),weight.ravel())
    b = np.linalg.eigh(matrix)[1][:,-1]
    if b[1]<0:
        b = -b
    alignment = np.einsum("...i,i->...",n,b)
    n[alignment<0.] *= -1.
    return frame(b),n,weight*np.abs(alignment)
