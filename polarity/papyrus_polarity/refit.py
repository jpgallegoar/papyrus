"""Refit the 90 signed fiber coefficients from a small, explicit table of orientation labels."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import numpy as np
from .fiber_sign import moments

SOURCE='https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr'
ROOT=Path(__file__).resolve().parent


def check(flag,why):
    if not flag:
        raise ValueError(why)


def validate(table):
    rows=table['tiles']
    check(table['volume']==SOURCE and table['order']=='zyx' and table['level']==2 and len(rows)==384
          and table['bounds']=='half-open' and table['tag']=='PHerc1667','Unknown acquisition')
    check(len({r['sha256'] for r in rows})==len({r['key'] for r in rows})==384,'Repeated example')
    for i,r in enumerate(rows):
        check(re.fullmatch('[0-9]+/[0-9]+/[0-9]+',r['key']) is not None,'Unrecognized chunk')
        a=np.array([int(x) for x in r['key'].split('/')])
        check(i==r['index'] and all(v<q for v,q in zip(a,[46,29,29])) and
              (128*a).tolist()==r['start'] and (128*(a+1)).tolist()==r['stop'] and
              (512*a).tolist()==r['level0_start'] and (512*(a+1)).tolist()==r['level0_stop'],
              'Unexpected coordinates')
        check(('target' in r)==(r['basis'] in ('material','edge')),'Incomplete basis')
        if 'target' in r:
            n=np.asarray(r['target'])
            check(n.shape==(3,) and abs(np.linalg.norm(n)-1.)<1.e-5 and min(r['front'],r['back'])>=32,
                  'Unsupported orientation')
    selected=[r for r in rows if 'target' in r]
    check(len(selected)==207 and sum(r['basis']=='edge' for r in selected)==167,'Incomplete labels')
    return selected


def payload(row,local=None):
    if local is None:
        host,path=SOURCE.split('://')[1].split('/',1)
        c=http.client.HTTPSConnection(host,timeout=60)
        try:
            c.request('GET','/'+path+'/2/'+row['key'],headers={'Accept-Encoding':'identity'})
            r=c.getresponse()
            check(r.status==200,'Check the public CT endpoint')
            body=r.read(128**3+1)
        finally:
            c.close()
    else:
        root=Path(local).resolve()
        path=root/'2'/row['key']
        check(root.is_dir() and path.resolve()==path and path.is_relative_to(root) and path.stat().st_size==128**3,
              'Expected a local uncompressed level two chunk')
        body=path.read_bytes()
    return decode(row,body)


def decode(row,body):
    check(len(body)==128**3 and hashlib.sha256(body).hexdigest()==row['sha256'],'Incorrect CT bytes')
    return np.frombuffer(body,dtype=np.uint8).reshape(128,128,128)


def solve(table,loader):
    features=[]
    y=[]
    for row in validate(table):
        x,axis=moments(loader(row))
        dot=float(axis@np.asarray(row['target']))
        check(abs(dot)>.9999,'Unexpected texture pole')
        features.append(x)
        y.append(1. if dot>0 else -1.)
    f=np.array(features,dtype=np.float64)
    scale=np.maximum(np.sqrt(np.mean(f**2,axis=0)),1.e-7)
    f/=scale
    m=f.T@f+len(y)*np.eye(90)
    v=f.T@np.asarray(y)
    w=np.linalg.solve(m,v)
    check(np.max(abs(m@w-v))<1.e-6 and np.isfinite(w).all(),'Unstable fit')
    return w/scale


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output',type=Path,help='New .npy coefficient file')
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--local',type=Path,help='Root of the published uncompressed Zarr store')
    mode.add_argument('--public',action='store_true',help='Read the 207 individually hashed public chunks via HTTPS')
    args=cli.parse_args()
    check(args.output.suffix=='.npy' and not args.output.exists(),'Choose a new .npy file')
    data=(ROOT/'face-table.json').read_bytes()
    check(hashlib.sha256(data).hexdigest()=='7c81f74b63d17dc6eb7ae50746acb12d963f77065db4a9ffdd0769023d72131a','Unexpected training table')
    table=json.loads(data)
    w=solve(table,lambda rec:payload(rec,args.local))
    with args.output.open('xb') as stream:
        np.save(stream,w,allow_pickle=False)
    print('Verified and fit 207 independent cube labels. Neighboring cubes may share a sheet.')


if __name__=='__main__':
    main()
