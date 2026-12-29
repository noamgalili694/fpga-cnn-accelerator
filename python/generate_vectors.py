#!/usr/bin/env python3
"""Create bit-accurate 28x28 pixel vectors / conv+Leaky+pool golden for RTL.

Default: two DETERMINISTIC SYNTHETIC digit-shaped images. This can run offline.
Real MNIST: --mnist-npz path/to/mnist.npz; x_test[0:2] from real MNIST.
Download MNIST yourself from https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
or pass --download-mnist to retrieve it using Python network access on your PC.
Python is a data generator/oracle ONLY, never FPGA training.
"""
import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
W = H = 28
KERNELS = [
    [0,0,0,0,1,0,0,0,0],  # center intensity
    [0,0,0,0,-1,0,0,0,0], # negative center: exercise Leaky path
    [0,0,0,1,0,-1,0,0,0],# horizontal edge
    [0,1,0,0,0,0,0,-1,0],# vertical edge
]

def synthetic(label):
    """Create readable, shaded digit-shaped 28x28 image; not MNIST."""
    a = [[0 for _ in range(28)] for _ in range(28)]
    if label == 8:
        # Two thick ellipses sharing a narrow center.
        centers = [(13.5, 8.5, 7.8, 5.9), (13.5, 19.5, 7.8, 6.0)]
        for y in range(28):
            for x in range(28):
                d = min(abs(((x-cx)/rx)**2+((y-cy)/ry)**2-0.67) for cx,cy,rx,ry in centers)
                if d < 0.19: a[y][x] = max(10, min(127, round((0.19-d)/0.19*127)))
    else:
        for y in range(28):
            for x in range(28):
                # Stylized "3" from two right-facing elliptical arcs.
                d = min(abs(((x-12.5)/7.7)**2+((y-cy)/5.8)**2-0.72)
                        for cy in (8.3,19.0))
                if x > 9 and d < 0.21:
                    a[y][x] = max(7,min(127,round((0.21-d)/0.21*127)))
    return a

def leaky(x):
    return x if x > 0 else x // 2  # Verilog signed arithmetic shift >>> 1

def compute(image):
    all_features=[]; all_argmax=[]; all_masks=[]
    for ker in KERNELS:
        conv = [[0]*26 for _ in range(26)]
        act = [[0]*26 for _ in range(26)]
        mask = []
        for row in range(26):
            for col in range(26):
                v = sum(image[row+dy][col+dx]*ker[dy*3+dx]
                        for dy in range(3) for dx in range(3))
                assert -(1<<23) <= v < (1<<23)
                conv[row][col] = v
                act[row][col] = leaky(v)
                mask.append(1 if v>0 else 0)
        all_masks.extend(mask)
        for py in range(13):
            for px in range(13):
                y=py*2; x=px*2
                items=[act[y][x],act[y][x+1],act[y+1][x],act[y+1][x+1]]
                idx=items.index(max(items)) # tie to earliest TL,TR,BL,BR
                all_features.append(items[idx])
                all_argmax.append(idx)
    assert len(all_features)==676 and len(all_argmax)==676 and len(all_masks)==2704
    return all_features, all_argmax, all_masks

def write_lines(path, values, width):
    with path.open('w',encoding='ascii') as f:
        for v in values:
            f.write(f'{v & ((1<<width)-1):0{(width+3)//4}X}\n')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mnist-npz',type=Path,help='Use x_test[0:2] from real MNIST instead of synthetic')
    ap.add_argument('--download-mnist',action='store_true',help='Try downloading official MNIST npz to this folder')
    ap.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'vectors')
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.download_mnist:
        args.mnist_npz = args.mnist_npz or Path(__file__).resolve().parent/'mnist.npz'
        if not args.mnist_npz.exists():
            print('Downloading the public Keras MNIST archive...')
            urlretrieve(URL,args.mnist_npz)
    if args.mnist_npz:
        import numpy as np
        with np.load(args.mnist_npz,allow_pickle=False) as ds:
            x=ds['x_test'][:2]; y=ds['y_test'][:2]
        assert x.shape==(2,28,28),f'MNIST shape mismatch: {x.shape}'
        # Signed 8-bit safe: values 0..255 -> 0..127 using /2 and floor.
        samples=[[[int(px)//2 for px in row] for row in im] for im in x]
        labels=[int(lbl) for lbl in y]
        source='real_mnist_test_0_1'; origin=str(args.mnist_npz)
    else:
        labels=[8,3]
        samples=[synthetic(lbl) for lbl in labels]
        source='deterministic_synthetic_digit_shapes'; origin='generated_offline'
    write_lines(args.out/'kernel_weights.mem',[w for ker in KERNELS for w in ker],8)
    stats=[]
    for idx,image in enumerate(samples):
        assert len(image)==28 and all(len(r)==28 for r in image)
        pixels=sum(image,[])
        assert len(pixels)==784 and all(0<=v<=127 for v in pixels)
        packed=[sum(pixels[4*k+j]<<(8*j) for j in range(4)) for k in range(196)]
        f,am,m=compute(image)
        write_lines(args.out/f'image_{idx}.mem',packed,32)
        write_lines(args.out/f'expected_{idx}_features.mem',f,32)
        write_lines(args.out/f'expected_{idx}_argmax.mem',am,8)
        write_lines(args.out/f'expected_{idx}_masks.mem',m,8)
        stats.append({'index':idx,'label':labels[idx], 'min_pixel':min(pixels),'max_pixel':max(pixels),
                      'nonzero_pixels':sum(v!=0 for v in pixels),
                      'min_feature':min(f),'max_feature':max(f),'neg_features':sum(v<0 for v in f),
                      'positive_masks':sum(m)})
    (args.out/'metadata.json').write_text(json.dumps({
       'source':source,'origin':origin,'source_url':URL if args.mnist_npz else None,
       'input_scale':'uint8 0..255 scaled to signed int8 0..127 by x//2' if args.mnist_npz else 'synthetic signed int8 0..127',
       'input_pixels':784,'staging_words':196,'features':676,
       'masks':2704,'leaky_negative_slope':'1/2 arithmetic >>1',
       'samples':stats},indent=2)+'\n',encoding='utf-8')
    for s in stats:
        print('GENERATED',source,s)
    print('Vectors in:', args.out)

if __name__=='__main__': main()
