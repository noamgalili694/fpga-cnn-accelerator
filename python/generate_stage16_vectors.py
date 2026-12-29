#!/usr/bin/env python3
"""V11 Stage16: balanced, disjoint x_train TRAIN/VALIDATION and independent golden.
Full: 100 TRAIN + 100 VALIDATION, 3 epochs; smoke: 20 + 10, 1 epoch.
Only RTL TRAIN 0x140 performs training in ModelSim; Python is an oracle.
"""
import argparse, hashlib, json, random
from pathlib import Path
from urllib.request import urlretrieve
from generate_vectors import KERNELS
from generate_stage6_vectors import ROOT,V,URL,features,predict,grad_conv,step8,step32,wrhex,write_image,weight
from generate_stage14_vectors import fixture_data

FEATURES,CLASSES=676,10


def balanced_data(path,divisor,train_per_class,val_per_class):
    import numpy as np
    with np.load(path,allow_pickle=False) as ds:
        xs,ys=ds['x_train'],ds['y_train']
        assert xs.shape==(60000,28,28)
        byclass=[np.flatnonzero(ys==c).tolist() for c in range(10)]
        trids=[byclass[c][r] for r in range(train_per_class) for c in range(10)]
        vaids=[byclass[c][train_per_class+r] for r in range(val_per_class) for c in range(10)]
        assert set(trids).isdisjoint(vaids)
        tr=(xs[trids]//divisor).tolist()
        va=(xs[vaids]//divisor).tolist()
        assert all(int(ys[idx])==i%10 for i,idx in enumerate(trids))
        assert all(int(ys[idx])==i%10 for i,idx in enumerate(vaids))
    return tr,[i%10 for i in range(len(tr))],va,[i%10 for i in range(len(va))],dict(
        source='real_Keras_MNIST',train_partition='x_train',validation_partition='x_train',
        test_partition_used=False,train_indices=trids,validation_indices=vaids,
        train_validation_disjoint=True)


def digest(values):
    return hashlib.sha256(','.join(map(str,values)).encode('ascii')).hexdigest()


def run_arm(mode,train,train_labels,val,val_labels,orders,fc_init,bias_init,conv_init,epochs,checkpoint_every):
    fc,bias,conv=fc_init.copy(),bias_init.copy(),conv_init.copy()
    tag='s16_'+mode
    updates=0;checkpoints=[];results=[]
    ntrain,nval=len(train),len(val)
    # For frozen Conv feature extraction is invariant; cache only that arm.
    tf=[features(im,conv) for im in train] if mode=='frozen' else None
    vf=[features(im,conv)[0] for im in val] if mode=='frozen' else None

    def save_banks(stem):
        wrhex(V/f'{stem}_fc.mem',fc,8)
        wrhex(V/f'{stem}_bias.mem',bias,32)
        wrhex(V/f'{stem}_conv.mem',conv,8)

    def evaluate(ep):
        hist=[0]*10; confusion=[[0]*10 for _ in range(10)]
        unique=set();zeros=0;predictions=[]
        for i,(im,lbl) in enumerate(zip(val,val_labels)):
            feat=vf[i] if vf is not None else features(im,conv)[0]
            scores,pred=predict(feat,fc,bias)
            wrhex(V/f'{tag}_epoch{ep}_val{i}_scores.mem',scores,48)
            wrhex(V/f'{tag}_epoch{ep}_val{i}_digit.mem',[pred],8)
            predictions.append(pred);hist[pred]+=1;confusion[lbl][pred]+=1
            unique.add(tuple(feat));zeros+=int(not any(feat))
        correct=sum(confusion[c][c] for c in range(10))
        results.append(dict(epoch=ep,correct=correct,total=nval,
            accuracy_pct=round(100*correct/nval,2),predictions=predictions,
            histogram=hist,confusion=confusion,unique_features=len(unique),zero_features=zeros,
            fc_endpoints=sum(w in (-128,127) for w in fc),
            conv_endpoints=sum(w in (-128,127) for w in conv)))
        save_banks(f'{tag}_epoch{ep}_weights')
        print(f'[S16 GOLDEN] {mode}: epoch={ep} valid={correct}/{nval} unique={len(unique)} zero={zeros}',flush=True)

    evaluate(0)
    for step in range(ntrain*epochs):
        idx=orders[step//ntrain][step%ntrain]
        im,label=train[idx],train_labels[idx]
        wrhex(V/f'{tag}_step{step}_image_index.mem',[idx],8)
        feat,arg,mask=tf[idx] if tf is not None else features(im,conv)
        scores,pred=predict(feat,fc,bias)
        rival=max((c for c in range(10) if c!=label),key=lambda c:scores[c])
        need=int(scores[label]<scores[rival]+4)
        if need:
            delta=[0]*10;delta[label]=-1;delta[rival]=1
            if mode=='joint':
                df=[sum(delta[c]*fc[c*FEATURES+j] for c in range(10)) for j in range(FEATURES)]
                cg=grad_conv(im,mask,arg,df)  # BEFORE FC updates
            fc=[step8(w,delta[c]*feat[j]) for c in range(10)
                for j,w in enumerate(fc[c*FEATURES:(c+1)*FEATURES])]
            bias=[step32(b,d) for b,d in zip(bias,delta)]
            if mode=='joint':conv=[step8(w,g) for w,g in zip(conv,cg)]
            updates+=1
        wrhex(V/f'{tag}_step{step}_prediction.mem',[pred],8)
        wrhex(V/f'{tag}_step{step}_update.mem',[need],8)
        if (step+1)%checkpoint_every==0:
            save_banks(f'{tag}_checkpoint{step}')
            checkpoints.append(dict(global_step=step,updates_so_far=updates,
                conv_changed=sum(a!=b for a,b in zip(conv,conv_init)),
                fc_endpoints=sum(w in (-128,127) for w in fc),
                conv_endpoints=sum(w in (-128,127) for w in conv)))
        if (step+1)%ntrain==0:evaluate((step+1)//ntrain)
    if mode=='frozen':assert conv==conv_init
    best_epoch=max(range(epochs+1),key=lambda ep:results[ep]['correct'])
    return dict(results=results,checkpoints=checkpoints,updates_total=updates,
        final_conv_changed=sum(a!=b for a,b in zip(conv,conv_init)),
        best_validation_epoch=best_epoch,
        best_validation_correct=results[best_epoch]['correct'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mnist-npz',type=Path)
    ap.add_argument('--download-mnist',action='store_true')
    ap.add_argument('--pixel-divisor',type=int,choices=(2,4),default=4)
    ap.add_argument('--order',choices=('cyclic','shuffle'),default='cyclic')
    ap.add_argument('--smoke',action='store_true',help='20 train / 10 val / 1 epoch')
    ap.add_argument('--fixture',action='store_true',help='synthetic smoke only, never MNIST')
    args=ap.parse_args()
    if args.fixture and not args.smoke:ap.error('--fixture requires --smoke')
    ntrain,nval,epochs,checkpoint=((20,10,1,5) if args.smoke else (100,100,3,25))
    V.mkdir(parents=True,exist_ok=True)
    if args.fixture:
        train,train_labels,val,val_labels,src=fixture_data()
        src=dict(src,train_validation_disjoint=False,test_partition_used=False)
    else:
        path=args.mnist_npz or ROOT/'python'/'mnist.npz'
        if not path.exists():
            if not args.download_mnist:ap.error(f'Missing MNIST {path}; use --mnist-npz or --download-mnist')
            print('Downloading MNIST ...',flush=True);urlretrieve(URL,path)
        train,train_labels,val,val_labels,src=balanced_data(path,args.pixel_divisor,ntrain//10,nval//10)
    assert len(train)==ntrain and len(val)==nval
    assert train_labels==[i%10 for i in range(ntrain)]
    assert val_labels==[i%10 for i in range(nval)]
    assert all(0<=v<=127 for im in train+val for row in im for v in row)
    for i,(im,label) in enumerate(zip(train,train_labels)):write_image(f's16_train{i}',im,label)
    for i,(im,label) in enumerate(zip(val,val_labels)):write_image(f's16_val{i}',im,label)
    fc0=[weight(c,i) for c in range(10) for i in range(676)]
    bias0=[(c-5)*13 for c in range(10)]
    conv0=[w for ker in KERNELS for w in ker]
    assert len(fc0)+len(bias0)+len(conv0)==6806
    wrhex(V/'classifier_weights.mem',fc0,8)
    wrhex(V/'classifier_biases.mem',bias0,32)
    wrhex(V/'kernel_weights.mem',conv0,8)
    wrhex(V/'stage16_config.mem',[ntrain,nval,epochs,checkpoint],32)
    orders=[]
    for ep in range(epochs):
        order=list(range(ntrain))
        if args.order=='shuffle':random.Random(20261224+ep*997).shuffle(order)
        orders.append(order)
    arms={}
    for mode in ('frozen','joint'):
        print(f'[S16 GOLDEN] computing {mode}',flush=True)
        arms[mode]=run_arm(mode,train,train_labels,val,val_labels,orders,
                            fc0,bias0,conv0,epochs,checkpoint)
    assert arms['frozen']['results'][0]==arms['joint']['results'][0]
    metadata=dict(config=dict(train=ntrain,validation=nval,epochs=epochs,
        checkpoint_every=checkpoint,label_order=args.order,epoch_orders=orders,
        input=f'x//{args.pixel_divisor} signed int8',
        feature_format='SIGNED 24-bit pooled features',
        learning_rule='Stage6 sign-step ±1, hinge margin=4',
        frozen_csr=0,joint_csr=1,smoke=args.smoke),dataset=src,
        initial_digest=dict(fc=digest(fc0),bias=digest(bias0),conv=digest(conv0)),arms=arms)
    (V/'stage16_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf8')
    print('[S16 SUMMARY] source:',src['source'], 'frozen:',[r['correct'] for r in arms['frozen']['results']],
          'joint:',[r['correct'] for r in arms['joint']['results']],flush=True)
    print('Python vectors ready. Hardware accuracy NOT yet verified.',flush=True)

if __name__=='__main__':main()
