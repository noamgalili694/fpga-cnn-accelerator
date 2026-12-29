#!/usr/bin/env python3
"""Stage17 hardware one-TRAIN Golden (Python oracle ONLY).
Requires Stage16 --smoke generated vectors. Creates two-image EVAL before/after
one actual RTL hardware TRAIN, in both frozen/joint modes, without touching RTL.
"""
import argparse, hashlib, json
from pathlib import Path
from generate_stage6_vectors import V, features, predict, grad_conv, step8, step32, wrhex

OUT=V/'stage17'

def signed_hex(name, width):
    raw=[int(x.strip(),16) for x in (V/name).read_text().splitlines() if x.strip()]
    mask=1<<(width-1)
    return [v-(1<<width) if v&mask else v for v in raw]

def read_image(name):
    words=signed_hex(name,32)
    assert len(words)==196, (name,len(words))
    p=[(w>>(8*lane))&255 for w in words for lane in range(4)]
    assert len(p)==784 and all(p0<=127 for p0 in p)
    return [p[r*28:(r+1)*28] for r in range(28)]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--allow-fixture',action='store_true',help='ONLY for offline static selftest (never FPGA accuracy)')
    args=ap.parse_args()
    metadata=json.loads((V/'stage16_metadata.json').read_text())
    cfg=metadata['config']
    assert (cfg['train'],cfg['validation'],cfg['epochs'],cfg['smoke'])==(20,10,1,True), 'Generate Stage16 with --smoke first; full-vectors are not a Stage17 bring-up fixture'
    src=metadata['dataset']['source']
    if src!='real_Keras_MNIST' and not args.allow_fixture:
        raise ValueError('Stage17 hardware smoke requires real MNIST. Regenerate Stage16 with --smoke --download-mnist')
    fc0=signed_hex('classifier_weights.mem',8)
    bias0=signed_hex('classifier_biases.mem',32)
    conv0=signed_hex('kernel_weights.mem',8)
    assert (len(fc0),len(bias0),len(conv0))==(6760,10,36)
    train_img=read_image('s16_train0_image.mem')
    train_label=signed_hex('s16_train0_label.mem',8)[0]
    vals=[read_image(f's16_val{i}_image.mem') for i in range(2)]
    labels=[signed_hex(f's16_val{i}_label.mem',8)[0] for i in range(2)]
    assert 0<=train_label<10 and all(0<=x<10 for x in labels)
    OUT.mkdir(parents=True,exist_ok=True)
    # Deterministic readback sample: include changed/non-changed values in both classes.
    indices=set(range(10))
    results={}
    for mode in ('frozen','joint'):
        fc=fc0.copy();bias=bias0.copy();conv=conv0.copy()
        predictions={}
        for i,(im,label) in enumerate(zip(vals,labels)):
            feats,_,_=features(im,conv)
            scores,digit=predict(feats,fc,bias)
            wrhex(OUT/f'{mode}_before_val{i}_scores.mem',scores,48)
            wrhex(OUT/f'{mode}_before_val{i}_pred.mem',[digit],8)
            # Must reproduce the existing Stage16 Python oracle before any update.
            assert scores==signed_hex(f's16_{mode}_epoch0_val{i}_scores.mem',48)
            assert digit==signed_hex(f's16_{mode}_epoch0_val{i}_digit.mem',8)[0]
            predictions[f'before{i}']=digit
        feat,arg,mask=features(train_img,conv)
        scores,train_pred=predict(feat,fc,bias)
        rival=max((c for c in range(10) if c!=train_label),key=lambda c:scores[c])
        update=int(scores[train_label]<scores[rival]+4)
        assert update==signed_hex(f's16_{mode}_step0_update.mem',8)[0]
        assert train_pred==signed_hex(f's16_{mode}_step0_prediction.mem',8)[0]
        if update:
            delta=[0]*10;delta[train_label]=-1;delta[rival]=1
            if mode=='joint':
                df=[sum(delta[c]*fc[c*676+j] for c in range(10)) for j in range(676)]
                conv_grad=grad_conv(train_img,mask,arg,df)
            fc=[step8(v, delta[c]*feat[j]) for c in range(10)
                for j,v in enumerate(fc[c*676:(c+1)*676])]
            bias=[step32(v, dv) for v,dv in zip(bias,delta)]
            if mode=='joint':conv=[step8(v,g) for v,g in zip(conv,conv_grad)]
        wrhex(OUT/f'{mode}_after1_fc.mem',fc,8)
        wrhex(OUT/f'{mode}_after1_bias.mem',bias,32)
        wrhex(OUT/f'{mode}_after1_conv.mem',conv,8)
        wrhex(OUT/f'{mode}_train0_pred.mem',[train_pred],8)
        wrhex(OUT/f'{mode}_train0_update.mem',[update],8)
        changes=[i for i,(a,b) in enumerate(zip(fc,fc0)) if a!=b]
        # sample indexed FC values across all 10 classes, and explicitly changed positions
        indices.update(range(0,6760,676))
        indices.update(range(675,6760,676))
        indices.update(changes[:30])
        indices.update(changes[-30:])
        for i,(im,label) in enumerate(zip(vals,labels)):
            feats,_,_=features(im,conv)
            scores,digit=predict(feats,fc,bias)
            wrhex(OUT/f'{mode}_after_val{i}_scores.mem',scores,48)
            wrhex(OUT/f'{mode}_after_val{i}_pred.mem',[digit],8)
            predictions[f'after{i}']=digit
        results[mode]={'train_prediction':train_pred,'train_label':train_label,
           'updated':update,'fc_weights_changed':len(changes),
           'conv_weights_changed':sum(a!=b for a,b in zip(conv,conv0)),
           'validation_predictions':predictions,'validation_labels':labels}
    selected=sorted(indices)
    assert all(0<=i<6760 for i in selected)
    wrhex(OUT/'fc_sample_indices.mem',selected,16)
    wrhex(OUT/'fc_sample_count.mem',[len(selected)],16)
    report={'source':src,'train_count':1,'val_count':2,
        'initial_hash':{k:hashlib.sha256((V/f'{k}.mem').read_bytes()).hexdigest()
           for k in ('classifier_weights','classifier_biases','kernel_weights')},
        'mode_results':results,'sample_fc_indices':selected}
    (OUT/'stage17_metadata.json').write_text(json.dumps(report,indent=2)+'\n')
    print('STAGE17 GOLDEN GENERATED: source=',src, 'FC readback sample=',len(selected))
    for mode in ('frozen','joint'):
        print(' ',mode,results[mode])
    print('Python Golden generated; NOT FPGA verified.')

if __name__=='__main__':main()
