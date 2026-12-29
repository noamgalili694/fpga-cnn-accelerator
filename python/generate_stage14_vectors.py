#!/usr/bin/env python3
"""V11 Stage14 FC-frozen Python GOLDEN oracle.
20 balanced train (2/class) and 10 disjoint test (1/class), 2 epochs.
Only training ORDER changes from verified Stage7; production RTL unchanged.
Writes expected scores, update flags, and checkpoint weight banks for RTL comparison.
Real Keras MNIST is REQUIRED unless --fixture is explicitly requested.
"""
import argparse, json, random
from pathlib import Path
from urllib.request import urlretrieve
from generate_vectors import KERNELS, synthetic
from generate_stage6_vectors import (V,ROOT,URL,features,predict,grad_conv,step8,step32,
                                     wrhex,write_image,weight)

NTRAIN=20
NTEST=10
EPOCHS=2
CLASSES=10
FEATURES=676
CHECKPOINT_EVERY=5

def actual_data(path, pixel_divisor):
    import numpy as np
    with np.load(path,allow_pickle=False) as ds:
        x_train=ds['x_train']; y_train=ds['y_train']
        x_test=ds['x_test']; y_test=ds['y_test']
        assert x_train.shape[1:]==(28,28) and x_test.shape[1:]==(28,28)
        train_indices=[]
        test_indices=[]
        for c in range(10):
            tr=[i for i,y in enumerate(y_train) if int(y)==c][:2]
            te=[i for i,y in enumerate(y_test) if int(y)==c][:1]
            assert len(tr)==2 and len(te)==1
            train_indices.append(tr)
            test_indices.append(te[0])
        # cyclic 0..9 then again 0..9, rather than 0,0,1,1... clustering
        train_ids=[train_indices[c][r] for r in range(2) for c in range(10)]
        train_labels=[c for r in range(2) for c in range(10)]
        test_labels=list(range(10))
        tr=[[[int(v)//pixel_divisor for v in row] for row in x_train[i]] for i in train_ids]
        te=[[[int(v)//pixel_divisor for v in row] for row in x_test[i]] for i in test_indices]
    assert all(0<=v<=127 for im in tr+te for row in im for v in row)
    return tr,train_labels,te,test_labels,dict(
        source='real_Keras_MNIST',train_partition='x_train',test_partition='x_test',
        train_indices=train_ids,test_indices=test_indices)

def fixture_data():
    # Explicitly synthetic smoke-test fixture. Never report this as MNIST accuracy.
    def shift(im,dx,dy):
        return [[im[min(27,max(0,y-dy))][min(27,max(0,x-dx))] for x in range(28)] for y in range(28)]
    tr=[]
    for r in range(2):
        for c in range(10):
            tr.append(shift(synthetic(8 if c%2==0 else 3),r+(c%3)-1,(c%5)-2))
    te=[shift(synthetic(8 if c%2==0 else 3),2-(c%4),(c%3)-1) for c in range(10)]
    return tr,[c for _ in range(2) for c in range(10)],te,list(range(10)),dict(source='SYNTHETIC_FIXTURE_NOT_MNIST')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mnist-npz',type=Path,help='Path to existing mnist.npz (for example Stage6/python/mnist.npz)')
    ap.add_argument('--download-mnist',action='store_true')
    ap.add_argument('--order',choices=['shuffle','cyclic'],default='cyclic',help='Deterministic order; cyclic matches Stage13 selected mode')
    ap.add_argument('--pixel-divisor',type=int,choices=[2,4],default=4,help='Stage13 selected pixel divisor is 4')
    ap.add_argument('--conv-mode',choices=['joint','frozen'],default='frozen',help='Stage14 integration TB requires frozen')
    ap.add_argument('--fixture',action='store_true',help='Generate non-MNIST offline fixture for format smoke test ONLY')
    args=ap.parse_args()
    V.mkdir(exist_ok=True,parents=True)
    if args.fixture:
        tr,tl,te,el,source=fixture_data()
    else:
        path=args.mnist_npz or ROOT/'python'/'mnist.npz'
        if not path.exists():
            if not args.download_mnist:
                ap.error('Real MNIST file not found: use --download-mnist or --mnist-npz PATH; do not mistake fixture for real MNIST')
            print('Downloading MNIST...')
            urlretrieve(URL,path)
        tr,tl,te,el,source=actual_data(path,args.pixel_divisor)
    if args.conv_mode!='frozen':
        ap.error('This Stage14 RTL integration test intentionally requires --conv-mode frozen; Stage8 already tested joint mode.')
    assert len(tr)==NTRAIN and len(te)==NTEST
    assert tl==list(range(10))*2 and el==list(range(10))
    for i,(im,label) in enumerate(zip(tr,tl)):
        write_image(f's8_train{i:d}',im,label)
    for i,(im,label) in enumerate(zip(te,el)):
        write_image(f's8_eval{i:d}',im,label)
    fc=[weight(c,i) for c in range(10) for i in range(FEATURES)]
    bias=[(c-5)*13 for c in range(10)]
    conv=[w for ker in KERNELS for w in ker]
    wrhex(V/'classifier_weights.mem',fc,8)
    wrhex(V/'classifier_biases.mem',bias,32)
    wrhex(V/'kernel_weights.mem',conv,8)
    checkpoints=[]
    results=[]
    def eval_epoch(epoch):
        correct=0; preds=[]; hist=[0]*CLASSES; feature_unique=set(); zeros=0
        for s,(im,label) in enumerate(zip(te,el)):
            f,_,_=features(im,conv)
            scores,pred=predict(f,fc,bias)
            wrhex(V/f's8_epoch{epoch}_eval{s:d}_scores.mem',scores,48)
            wrhex(V/f's8_epoch{epoch}_eval{s:d}_digit.mem',[pred],8)
            correct+=pred==label; preds.append(pred); hist[pred]+=1
            feature_unique.add(tuple(f));zeros+=not any(f)
        line=dict(epoch=epoch,correct=correct,total=NTEST,predictions=preds,histogram=hist,
                  unique_features=len(feature_unique),zero_features=zeros,
                  fc_endpoints=sum(x in (-128,127) for x in fc),
                  conv_endpoints=sum(x in (-128,127) for x in conv))
        results.append(line)
        print('[S8 PYTHON EVAL]',line)
    eval_epoch(0)
    updates=0
    # Complete permutation in each epoch; same images, initial parameters, and test split.
    epoch_orders=[]
    for ep in range(EPOCHS):
        order=list(range(NTRAIN))
        if args.order=='shuffle':
            random.Random(20261224 + ep*997).shuffle(order)
        assert sorted(order)==list(range(NTRAIN))
        epoch_orders.append(order)
    print('[S8 ORDER]',args.order,'epoch1=',epoch_orders[0],'epoch2=',epoch_orders[1])
    for i in range(EPOCHS*NTRAIN):
        s=epoch_orders[i//NTRAIN][i%NTRAIN]
        wrhex(V/f's8_step{i:d}_image_index.mem',[s],8)
        im=tr[s];label=tl[s]
        feat,arg,mask=features(im,conv)
        scores,pred=predict(feat,fc,bias)
        rival=max((c for c in range(CLASSES) if c!=label),key=lambda c:scores[c])
        need=int(scores[label]<scores[rival]+4)
        delta=[0]*CLASSES
        if need:delta[label]=-1;delta[rival]=1
        if need:
            if args.conv_mode=='joint':
                df=[sum(delta[c]*fc[c*FEATURES+j] for c in range(CLASSES)) for j in range(FEATURES)]
                cgrad=grad_conv(im,mask,arg,df)
            fc=[step8(w,delta[c]*feat[j]) for c in range(CLASSES) for j,w in enumerate(fc[c*FEATURES:(c+1)*FEATURES])]
            bias=[step32(b,d) for b,d in zip(bias,delta)]
            if args.conv_mode=='joint':
                conv=[step8(w,g) for w,g in zip(conv,cgrad)]
            updates+=1
        wrhex(V/f's8_step{i:d}_prediction.mem',[pred],8)
        wrhex(V/f's8_step{i:d}_update.mem',[need],8)
        if (i+1)%CHECKPOINT_EVERY==0:
            wrhex(V/f's8_checkpoint{i:d}_fc.mem',fc,8)
            wrhex(V/f's8_checkpoint{i:d}_bias.mem',bias,32)
            wrhex(V/f's8_checkpoint{i:d}_conv.mem',conv,8)
            checkpoints.append(dict(global_step=i,updates_so_far=updates,
                 fc_endpoints=sum(x in (-128,127) for x in fc),conv_endpoints=sum(x in (-128,127) for x in conv)))
        if (i+1)%NTRAIN==0:eval_epoch((i+1)//NTRAIN)
    meta=dict(config=dict(train=NTRAIN,test=NTEST,epochs=EPOCHS,checkpoint_every=CHECKPOINT_EVERY,
         label_order=args.order,epoch_orders=epoch_orders,input=f'x//{args.pixel_divisor} signed int8',
         weight_update='V11 Stage6 sign step ±1',conv_mode=args.conv_mode),dataset=source,
         results=results,checkpoints=checkpoints,updates_total=updates)
    (V/'stage8_metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print('DONE. V11 STAGE8 DATA SOURCE:',source['source'])
    print('Golden:',V,'updates:',updates)

if __name__=='__main__':main()
