from hashlib import sha256
import numpy as np
from .basis import check
from .face import decide,coefficients
from .local_fiber import decision
from .packet import solve,amount


def identify(ct,axis):
    vote,policy=decide(ct,axis)
    pole=1 if policy=='forward' else -1
    if ct.shape==(256,)*3 and ct.any():
        f,m=decision(ct,coefficients(),axis)
        check(m['origin']==[19.5]*3 and abs(m['global_score']-vote['strength'])<1.e-5,'Incorrect fiber response')
        basis,cert=solve(f['local'],amount(ct),pole)
    else:
        basis=np.full((28,)*3,pole,'i1')
        cert=dict(flow=0,flat=0,crossings=0,switched=0)
    check((abs(basis)==1).all() and ((basis.min()!=basis.max())==bool(cert['switched'])),'Invalid partition')
    vote['partition']=dict(cert,sha=sha256(memoryview(np.ascontiguousarray(basis))).hexdigest())
    return pole,basis,vote
