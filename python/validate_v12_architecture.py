"""V12 independent software architectural checks; NOT RTL/Timing proof."""
import random

FEATURES, CLASSES = 676, 10
M48=(1<<48)-1

def signed(v,n):
    v &= (1<<n)-1
    return v - (1<<n) if v & (1<<(n-1)) else v

def fc_serial(features,weights,bias):
    out=[]
    for cls in range(CLASSES):
        a=0
        for f in range(FEATURES):
            a = signed(a + signed(features[f],24)*signed(weights[cls*FEATURES+f],8),48)
        out.append(signed(a + signed(bias[cls],32),48))
    return out

def fc_parallel(features,weights,bias):
    banks=[weights[c*FEATURES:(c+1)*FEATURES] for c in range(CLASSES)]
    accum=[0]*CLASSES
    for f in range(FEATURES):
        for c in range(CLASSES):
            accum[c]=signed(accum[c]+signed(features[f],24)*signed(banks[c][f],8),48)
    return [signed(accum[c]+signed(bias[c],32),48) for c in range(CLASSES)]

def pool_ref(a,b,c,d):
    vals=[a,b,c,d]
    best=vals[0]; idx=0
    for i in range(1,4):
        if vals[i]>best: best=vals[i];idx=i
    return best,idx

def pool_balanced(a,b,c,d):
    top=(b,1) if b>a else (a,0)
    bottom=(d,3) if d>c else (c,2)
    return bottom if bottom[0]>top[0] else top

def main():
    rnd=random.Random(0x12AACC)
    for i in range(100):
        features=[rnd.randint(-(1<<23),(1<<23)-1) for _ in range(FEATURES)]
        weights=[rnd.randint(-128,127) for _ in range(FEATURES*CLASSES)]
        bias=[rnd.randint(-(1<<31),(1<<31)-1) for _ in range(CLASSES)]
        a=fc_serial(features,weights,bias)
        b=fc_parallel(features,weights,bias)
        assert a==b,(i,a,b)
        assert a.index(max(a))==b.index(max(b))
    print('V12 PYTHON FC 10-LANE MATHEMATICAL EQUIVALENCE: PASS 100 production-size frames')
    for i in range(100_000):
        a,b,c,d=[rnd.randint(-(1<<23),(1<<23)-1) for _ in range(4)]
        if i%17==0: a=b=c=d=rnd.randint(-100,100)
        if i%29==0: a=b=c=-(1<<23);d=(1<<23)-1
        assert pool_ref(a,b,c,d)==pool_balanced(a,b,c,d)
    print('V12 PYTHON FORWARD MAXPOOL STABLE-ARGMAX EQUIVALENCE: PASS 100000 tiles')
    print('THEORETICAL FC MAC CYCLES: reference=6760 V12=676 ratio=10.0x; excludes argmax/control/other engines')
    print('NOTE: Python tests are NOT ModelSim, Fitter or FPGA evidence.')
if __name__=='__main__': main()
