import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates


def normalize(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def grid(shape, margin, step):
    axes = [np.arange(margin,n-margin,step,dtype=np.float32) for n in shape]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def sample(a, coords):
    return map_coordinates(a, np.moveaxis(coords,-1,0), order=1, prefilter=False, mode="nearest")


def gradients(a, xyz, radius):
    return np.stack([(sample(a,xyz+delta)-sample(a,xyz-delta))/(2*radius)
                     for delta in radius*np.eye(3,dtype=np.float32)],axis=-1)


def normalfield(grad, smooth, pole=None):
    shape = grad.shape[:-1]
    second = np.empty(shape+(3,3),np.float32)
    for j in range(3):
        for k in range(j+1):
            second[...,j,k] = second[...,k,j] = gaussian_filter(grad[...,j]*grad[...,k],smooth)
    avg = second.mean(axis=(0,1,2),dtype=float)
    if pole is None:
        main = np.linalg.eigh(avg)[1][:,-1]
        if main[1]<0:
            main = -main
    else:
        main = np.asarray(pole,dtype=float)
        if main.shape != (3,) or not np.isfinite(main).all() or np.linalg.norm(main)<.1:
            raise ValueError("Invalid reference axis")
        main = normalize(main)
    val, vec = np.linalg.eigh(second)
    n = vec[..., -1]
    dots = np.einsum("...d,d->...",n,main)
    n[dots<0] *= -1
    score = (val[...,2]-val[...,1])/np.maximum(val[...,2],1e-6)
    vertical = np.array([1,0,0],dtype=np.float32)-n[...,0:1]*n
    z_norm = np.linalg.norm(vertical,axis=-1)
    vertical = normalize(vertical)
    horiz = np.cross(n,vertical)
    weight = np.maximum(score,0.)**2 * np.abs(dots) * z_norm**2
    return n, vertical, horiz, weight, main


def centered(shape):
    axes=[]
    for n in shape:
        steps=(n-33)//4+1
        axes.append((np.arange(steps,dtype=np.float32)-(steps-1)*.5)*4+(n-1)*.5)
    return np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1)
