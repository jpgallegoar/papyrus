"""Write one standalone local review file containing the full CT input. Keep the output private."""
import argparse
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .polarity import orientation


def export_html(ct,microns,path,reference=None):
    """Evaluate one crop. Never send any information over a network."""
    target=Path(path)
    if target.suffix!='.html' or target.exists() or target.is_symlink():
        raise ValueError('Choose a new .html file')
    a=orientation(ct,microns=microns,reference=reference)
    x=np.ascontiguousarray(ct)
    info=dict(a.info(),microns=float(microns),sha=sha256(memoryview(x)).hexdigest())
    src=Path(__file__).with_name('viewer.html').read_text(encoding='utf-8')
    metadata=json.dumps(info,allow_nan=False,separators=(',',':'))
    if '<' in metadata or '>' in metadata or not all(src.count(k)==1 for k in ('__META__','__RAW__','__MAP__')):
        raise ValueError('Template changed')
    payload=src.replace('__META__',metadata).replace('__MAP__',b64encode(a.lattice.tobytes()).decode())
    head,tail=payload.split('__RAW__')
    with target.open('xb') as f:
        f.write(head.encode('utf-8'))
        f.write(b64encode(memoryview(x)))
        f.write(tail.encode('utf-8'))
    return info


def main():
    cmd=argparse.ArgumentParser(description=__doc__)
    cmd.add_argument('cube',type=Path,help='Native unsigned 8-bit cube as one .npy')
    cmd.add_argument('--microns',required=True,type=float)
    cmd.add_argument('--reference',nargs=3,type=float,metavar=('Z','Y','X'))
    cmd.add_argument('--output',type=Path,required=True)
    a=cmd.parse_args()
    if a.cube.suffix!='.npy' or not a.cube.is_file() or a.cube.stat().st_size>256**3+65536:
        cmd.error('Use a single .npy cube')
    try:
        x=np.load(a.cube,allow_pickle=False,mmap_mode='r')
        info=export_html(x,a.microns,a.output,a.reference)
        print('Created a local HTML file containing the complete CT. Input SHA-256',info['sha'])
    except (ArithmeticError,TypeError,ValueError,OSError,EOFError) as exc:
        cmd.error(str(exc))


if __name__=='__main__':
    main()
