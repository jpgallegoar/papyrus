"""Choose the reading direction from one native cube. Never uses the crop origin."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
from .fiber_sign import signed_axis

SHA='bb3d36987981bdbd68cb03bccfad8a030a397eeb750a9f315aa387af83aa8ce8'


@lru_cache(maxsize=1)
def coefficients():
    path=Path(__file__).resolve().with_name('sign-fit.npy')
    if not path.is_file() or path.is_symlink() or path.stat().st_size>8192:
        raise ValueError('Missing or invalid coefficients')
    data=path.read_bytes()
    if sha256(data).hexdigest()!=SHA:
        raise ValueError('Incorrect face model')
    w=np.load(BytesIO(data),allow_pickle=False)
    if w.dtype!=np.float64 or w.shape!=(90,) or not np.isfinite(w).all():
        raise ValueError('Incorrect coefficients')
    w.flags.writeable=False
    return w


def decide(ct,reference):
    axis=np.asarray(reference,dtype=float)
    if axis.shape!=(3,) or not np.isfinite(axis).all() or abs(np.linalg.norm(axis)-1.)>1.e-4:
        raise ValueError('Invalid chart')
    if ct.dtype!=np.uint8 or ct.ndim!=3 or min(ct.shape)<64 or max(ct.shape)>256:
        raise ValueError('Invalid CT')
    if not ct.any():
        return dict(strength=0.,axis_zyx=[0.,0.,0.],dot=0.),'forward'
    pole,q=signed_axis(ct,coefficients())
    dot=float(pole@axis)
    if not np.isfinite((dot,q)).all() or abs(dot)>1.0001:
        raise ValueError('Nonfinite fiber measurements')
    return dict(strength=q,axis_zyx=pole.tolist(),dot=dot),('forward' if dot>=0. else 'reverse')
