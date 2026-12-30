"""Crop-local choice of through-sheet direction in native ZYX order."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import affine_transform,map_coordinates
from .selector import identify
from .basis import tensors


@dataclass(frozen=True)
class Orientation:
    """The sign is relative to the supplied or inferred unsigned reference."""
    reference: np.ndarray
    sign: int
    texture_axis: np.ndarray
    strength: float
    alignment: float
    lattice: np.ndarray
    size: int
    certificate: dict

    @property
    def has_vote(self):
        return self.strength!=0. and self.alignment!=0.

    @property
    def axis(self):
        return self.sign*self.reference

    def opposite_weight(self,points=None):
        """Fraction for the orientation opposite to sign, not a confidence in ink."""
        if points is not None:
            p=np.asarray(points)
            if (p.ndim!=2 or p.shape[1]!=3 or p.dtype.kind not in 'fiu' or not np.isfinite(p).all()
                or (p<0).any() or (p>self.size-1).any()):
                raise ValueError('Expected N by 3 real ZYX positions inside this crop')
        if self.certificate['switched']==0:
            return np.zeros((self.size,)*3 if points is None else (len(p),),np.float32)
        opposite=(self.lattice!=self.sign).astype(np.uint8)
        kw=dict(order=1,output=np.float32,mode='nearest',prefilter=False)
        if points is not None:
            return map_coordinates(opposite,((p.astype(float)-19.5)/8.).T,**kw)
        return affine_transform(opposite,np.eye(3)/8.,offset=np.full(3,-19.5/8.),
                           output_shape=(self.size,)*3,**kw)

    def info(self):
        return dict(reference_zyx=self.reference.tolist(),sign=self.sign,axis_zyx=self.axis.tolist(),
            signed_texture_zyx=self.texture_axis.tolist(),strength=self.strength,alignment=self.alignment,
            has_vote=self.has_vote,edge_voxels=self.size,certificate=dict(self.certificate))


def orientation(ct,*,microns,reference=None):
    """Use an unmodified native uint8 cube. Scroll axis is Z. See README for polarity convention."""
    if (not isinstance(ct,np.ndarray) or ct.ndim!=3 or ct.dtype!=np.uint8 or len(set(ct.shape))!=1
        or len(ct) not in (64,128,192,256)):
        raise ValueError('Expected a 64, 128, 192 or 256 cube of raw uint8 CT in ZYX order')
    if (not isinstance(microns,(int,float,np.integer,np.floating)) or isinstance(microns,bool) or
          not np.isfinite(microns) or not 0<float(microns)*len(ct)<=2500.):
        raise ValueError('Expected a positive voxel size in microns and at most 2.5 mm per side')
    if reference is not None:
        b=np.asarray(reference)
        if b.dtype.kind not in 'fiu' or b.shape!=(3,) or not np.isfinite(b).all() or abs(np.linalg.norm(b)-1.)>1.e-4:
            raise ValueError('Expected a unit reference vector in ZYX order')
        b=b.astype(float,copy=True)
    else:
        b=tensors(np.ascontiguousarray(ct),sigma=1.5)[0]['n_bar']
    side,grid,vote=identify(np.ascontiguousarray(ct),b)
    axis=np.array(vote['axis_zyx'],dtype=float)
    for t in (b,grid,axis):
        t.flags.writeable=False
    return Orientation(b,side,axis,float(vote['strength']),float(vote['dot']),grid,len(ct),vote['partition'])
