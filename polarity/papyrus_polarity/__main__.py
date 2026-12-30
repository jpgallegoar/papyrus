"""Read an independent native CT cube and print the through-sheet convention in ZYX."""
import argparse
import json
from pathlib import Path
import numpy as np
from .polarity import orientation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cube',type=Path,help='Native unsigned 8-bit cube as a .npy file')
    p.add_argument('--microns',required=True,type=float,help='Voxel side length in microns')
    p.add_argument('--reference',nargs=3,type=float,metavar=('Z','Y','X'),help='Unit axis from this cube')
    p.add_argument('--output',type=Path,help='New .npz file with the coarse grid and axes')
    args=p.parse_args()
    if args.cube.suffix!='.npy' or not args.cube.is_file() or args.cube.stat().st_size>256**3+65536:
        p.error('Use an uncompressed cube.npy')
    if args.output is not None and (args.output.suffix!='.npz' or args.output.exists() or args.output.is_symlink()):
        p.error('Choose a new .npz output')
    try:
        x=np.load(args.cube,allow_pickle=False,mmap_mode='r')
        o=orientation(x,microns=args.microns,reference=args.reference)
        if args.output is not None:
            with args.output.open('xb') as f:
                np.savez(f,reference=o.reference,axis=o.axis,sign=o.sign,lattice=o.lattice,
                         strength=o.strength,alignment=o.alignment,has_vote=o.has_vote)
        print(json.dumps(o.info(),indent=2,allow_nan=False))
    except (OSError,ValueError,TypeError,ArithmeticError,EOFError) as e:
        p.error(str(e))


if __name__=='__main__':
    main()
