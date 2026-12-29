#!/usr/bin/env python3
"""V11 Stage6 Python *verification oracle*, not PC training.
Generate 4 TRAIN and 4 heldout EVAL samples (real Keras MNIST via --download-mnist).
Generate EXPECTED results of the FPGA's integer sign-step update after EACH sample;
RTL must reproduce them by issuing a single 0x140 TRAIN command per image.
"""
import argparse,json
from pathlib import Path
from urllib.request import urlretrieve
from generate_vectors import compute, synthetic, KERNELS
FEATURES=676
CLASSES=10

def weight(c,i):
    v=(c*71+i*113+(i*i%251)*19+17)%251
    return (v%9)-4 if (v%7)<3 else 0

def wrhex(path,values,width):
    with path.open('w',encoding='ascii') as f:
        for v in values:
            f.write(f'{v&((1<<width)-1):0{width//4}X}\n')
def leaky_backprop(g,positive):
    return g if positive else ((abs(g)+1)//2 * (1 if g>=0 else -1))
URL='https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'
ROOT=Path(__file__).resolve().parents[1]
V=ROOT/'vectors'

def images(args):
    mnist=args.mnist_npz or ROOT/'python'/'mnist.npz'
    if args.download_mnist and not mnist.exists():
        print('Downloading Keras MNIST archive...')
        urlretrieve(URL,mnist)
    if mnist.exists():
        import numpy as np
        with np.load(mnist,allow_pickle=False) as ds:
            tr=[[[int(x)//2 for x in row] for row in im] for im in ds['x_train'][:4]]
            tl=[int(y) for y in ds['y_train'][:4]]
            ev=[[[int(x)//2 for x in row] for row in im] for im in ds['x_test'][:4]]
            el=[int(y) for y in ds['y_test'][:4]]
        src='real_Keras_MNIST_train0-3_test0-3'
    else:
        print('WARNING: offline synthetic fixture, NOT actual MNIST. Use --download-mnist')
        def shift(a,dx):
            return [[a[y][min(27,max(0,x-dx))] for x in range(28)] for y in range(28)]
        tr=[synthetic(8),synthetic(3),shift(synthetic(8),1),shift(synthetic(3),-1)]
        tl=[8,3,8,3]
        ev=[shift(synthetic(8),-1),shift(synthetic(3),1),synthetic(8),synthetic(3)]
        el=[8,3,8,3]
        src='offline_synthetic_fixture'
    return tr,tl,ev,el,src

def features(im,conv):
    import generate_vectors
    old=generate_vectors.KERNELS
    generate_vectors.KERNELS=[conv[k*9:(k+1)*9] for k in range(4)]
    try:return compute(im)
    finally:generate_vectors.KERNELS=old

def predict(f,fc,bias):
    scores=[sum(f[i]*fc[c*FEATURES+i] for i in range(FEATURES))+bias[c] for c in range(CLASSES)]
    assert all(-(1<<47)<=x<(1<<47) for x in scores)
    return scores,max(range(CLASSES),key=lambda c:scores[c])

def grad_conv(im, mask, arg, df):
    flat=sum(im,[])
    ret=[]
    for k in range(4):
        dconv=[0]*676
        for tile in range(169):
            idx=k*169+tile
            a=arg[idx]
            r=2*(tile//13)+(a>>1)
            c=2*(tile%13)+(a&1)
            dconv[r*26+c]=leaky_backprop(df[idx],mask[k*676+r*26+c]==1)
        for tap in range(9):
            tr,tc=divmod(tap,3)
            g=sum(dconv[r*26+c]*flat[(r+tr)*28+c+tc] for r in range(26) for c in range(26))
            assert -(1<<63)<=g<(1<<63)
            ret.append(g)
    return ret

def step8(w,g):return min(127,max(-128,w-(1 if g>0 else -1 if g<0 else 0)))
def step32(w,g):return min(2**31-1,max(-2**31,w-(1 if g>0 else -1 if g<0 else 0)))
def write_image(prefix,im,label):
    pix=sum(im,[])
    assert len(pix)==784 and all(0<=x<=127 for x in pix)
    packed=[sum(pix[i*4+j]<<(j*8) for j in range(4)) for i in range(196)]
    wrhex(V/f'{prefix}_image.mem',packed,32)
    wrhex(V/f'{prefix}_label.mem',[label],8)

def evaluate(prefix,images,labels,conv,fc,bias):
    correct=0;preds=[]
    for i,(im,label) in enumerate(zip(images,labels)):
        f,_,_=features(im,conv)
        scores,pred=predict(f,fc,bias)
        wrhex(V/f'{prefix}_eval{i}_scores.mem',scores,48)
        wrhex(V/f'{prefix}_eval{i}_digit.mem',[pred],8)
        correct+=pred==label
        preds.append(pred)
    return correct,preds

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--download-mnist',action='store_true')
    parser.add_argument('--mnist-npz',type=Path)
    args=parser.parse_args()
    V.mkdir(exist_ok=True)
    train,labels,evals,eval_labels,source=images(args)
    fc=[weight(c,i) for c in range(10) for i in range(676)]
    bias=[(c-5)*13 for c in range(10)]
    conv=[w for ker in KERNELS for w in ker]
    wrhex(V/'classifier_weights.mem',fc,8)
    wrhex(V/'classifier_biases.mem',bias,32)
    wrhex(V/'kernel_weights.mem',conv,8)
    for i,(im,label) in enumerate(zip(train,labels)):write_image(f's6_train{i}',im,label)
    for i,(im,label) in enumerate(zip(evals,eval_labels)):write_image(f's6_eval{i}',im,label)
    results={'source':source,'train_labels':labels,'eval_labels':eval_labels,'baseline':{},'train':[],'final':{}}
    correct,preds=evaluate('s6_before',evals,eval_labels,conv,fc,bias)
    results['baseline']={'correct':correct,'total':4,'predictions':preds}
    for sample,(im,label) in enumerate(zip(train,labels)):
        feat,arg,mask=features(im,conv)
        scores,pred=predict(feat,fc,bias)
        rival=max((c for c in range(10) if c!=label),key=lambda c:scores[c])
        update=int(scores[label]<scores[rival]+4)
        delta=[0]*10
        if update:
            delta[label]=-1;delta[rival]=1
        grad_fc=[delta[c]*feat[i] for c in range(10) for i in range(676)]
        grad_feat=[sum(delta[c]*fc[c*676+i] for c in range(10)) for i in range(676)]
        conv_grads=grad_conv(im,mask,arg,grad_feat) if update else [0]*36
        if update:
            fc=[step8(w,g) for w,g in zip(fc,grad_fc)]
            bias=[step32(b,g) for b,g in zip(bias,delta)]
            conv=[step8(w,g) for w,g in zip(conv,conv_grads)]
        wrhex(V/f's6_train{sample}_pred_before.mem',[pred],8)
        wrhex(V/f's6_train{sample}_update.mem',[update],8)
        wrhex(V/f's6_train{sample}_after_fc.mem',fc,8)
        wrhex(V/f's6_train{sample}_after_bias.mem',bias,32)
        wrhex(V/f's6_train{sample}_after_conv.mem',conv,8)
        results['train'].append({'sample':sample,'label':label,'prediction_before':pred,
            'rival':rival,'updated':update,'nonzero_grad_fc':sum(x!=0 for x in grad_fc),
            'nonzero_grad_conv':sum(x!=0 for x in conv_grads)})
        print('STAGE6 GOLDEN TRAIN',results['train'][-1])
    correct,preds=evaluate('s6_after',evals,eval_labels,conv,fc,bias)
    results['final']={'correct':correct,'total':4,'predictions':preds}
    (V/'stage6_metadata.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf-8')
    print('[STAGE6 GOLDEN]',source,'EVAL',results['baseline'], '->',results['final'])
    print('Files:',V)
if __name__=='__main__':main()
