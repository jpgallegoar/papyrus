"""Rebuild a documented CT example from its native chunks and verify the direction and graph."""
from hashlib import sha256
import argparse
import http.client
from itertools import product
import json
from pathlib import Path
import numpy as np
from .polarity import orientation
HOST='vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com'
MANIFEST='f5fafbedb98af94d739ad7303c34e88ef7a6092a8faddf5690ceb289f5dd15ce'
TOTAL=128**3


def require(x,msg):
    if not x:
        raise ValueError(msg)


def specification(tag):
    data=Path(__file__).with_name('examples.json').read_bytes()
    require(sha256(data).hexdigest()==MANIFEST,'Incorrect fixture metadata')
    records=json.loads(data)
    require(tag in records,'Choose PHerc0211 or PHerc0800')
    e=records[tag]
    a=np.array(e['start'])
    end=(a+255)//128+1
    require(e['scroll']==tag and a.shape==(3,) and (a>=0).all() and (128*end<=e['shape']).all()
         and 3*128*end[0]<2*e['shape'][0],'Outside public example area')
    ids={'/'.join(map(str,k)) for k in product(*map(range,a//128,end))}
    require(set(e['chunks'])==ids and len(ids) in (12,18),'Unexpected chunk selection')
    return e


def rebuild(e,fetch):
    out=np.empty((256,)*3,dtype=np.uint8)
    a=np.asarray(e['start'])
    count=0
    for key,check in e['chunks'].items():
        chunk=fetch(key)
        require(len(chunk)==TOTAL and sha256(chunk).hexdigest()==check,'Unexpected bytes for chunk '+key)
        p=np.array(list(map(int,key.split('/'))))*128
        raw=np.frombuffer(chunk,dtype=np.uint8).reshape((128,)*3)
        lo=np.maximum(a,p)
        hi=np.minimum(a+256,p+128)
        def window(v):
            return tuple(map(slice,lo-v,hi-v))
        out[window(a)]=raw[window(p)]
        count+=int(np.prod(hi-lo))
    require(count==out.size and sha256(memoryview(out)).hexdigest()==e['cube'],'Incorrect reconstructed CT')
    out.flags.writeable=False
    return out


def example(tag,local=None):
    """Only this explicit example call, or refit with --public, can request remote data."""
    e=specification(tag)
    if local is not None:
        root=Path(local).resolve()
        def load(k):
            p=root/'0'/k
            require(p.resolve()==p and p.is_relative_to(root) and p.is_file() and p.stat().st_size==TOTAL,
                    'Expected an uncompressed native Zarr chunk at 0/'+k)
            return p.read_bytes()
        ct=rebuild(e,load)
    else:
        client=http.client.HTTPSConnection(HOST,timeout=60)
        def remote(k):
            path='/'+e['scroll']+'/volumes/'+e['volume']+'/0/'+k
            client.request('GET',path,headers={'Accept-Encoding':'identity'})
            r=client.getresponse()
            require(r.status==200 and r.getheader('Content-Length')==str(TOTAL),'Unexpected public data response for '+k)
            return r.read(TOTAL+1)
        try:
            ct=rebuild(e,remote)
        finally:
            client.close()
    return e,ct


def verify(e,ct):
    require(sha256(memoryview(ct)).hexdigest()==e['cube'],'Input mismatch')
    o=orientation(ct,microns=e['microns'])
    require(o.sign==e['sign'] and np.max(np.abs(o.reference-e['reference']))<1.e-5 and
           o.certificate==e['certificate'] and sha256(memoryview(o.lattice)).hexdigest()==e['certificate']['sha'],
           'Example does not match the recorded decision')
    return o


def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('example',choices=['PHerc0211','PHerc0800'])
    g=cmd.add_mutually_exclusive_group(required=True)
    g.add_argument('--local',type=Path,help='Root directory of the native uncompressed Zarr store')
    g.add_argument('--public',action='store_true',help='Request the individual example chunks by HTTPS')
    cmd.add_argument('--save',type=Path,help='Save the verified input in a new .npy file')
    a=cmd.parse_args()
    if a.save is not None and (a.save.suffix!='.npy' or a.save.exists() or a.save.is_symlink()):
        cmd.error('Choose a new .npy file')
    try:
        e,ct=example(a.example,a.local)
        q=verify(e,ct)
        if a.save is not None:
            with a.save.open('xb') as f:
                np.save(f,ct,allow_pickle=False)
        print(json.dumps(dict(verified=a.example,cube=e['cube'],start_zyx=e['start'],chunks=len(e['chunks']),
             microns=e['microns'],**q.info()),allow_nan=False,indent=2))
    except (OSError,ValueError,ArithmeticError,http.client.HTTPException) as err:
        cmd.error(str(err))


if __name__=='__main__':
    main()
