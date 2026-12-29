#!/usr/bin/env python3
"""Stage21 real Keras MNIST: 200 train (x_train), 1000 *test* (x_test),
3 epochs, deterministic per-epoch shuffle; two independent Golden arms.
FPGA TRAIN is performed later by the System Console script, not here.
"""
import argparse
import hashlib
import importlib
import json
import random
import shutil
import sys
from pathlib import Path

NTRAIN, NVAL, EPOCHS, CHECK_EVERY, SEED = 200, 1000, 3, 25, 20261227
ROOT=Path(__file__).resolve().parents[1]
# One independent Golden and hardware log namespace per shuffle seed. Never cross-contaminate.
BASE_SEED=20261227
SEED_IDS=(0,1,2)
ORACLE=None
V=None
OUT=None

def set_seed(seed_id):
    global SEED,ORACLE,V,OUT
    if seed_id not in SEED_IDS:raise ValueError('seed must be 0, 1 or 2')
    SEED=BASE_SEED+100003*seed_id
    ORACLE=ROOT/'stage21_oracle'/f'seed{seed_id}'
    V=ORACLE/'vectors'
    OUT=ROOT/'stage21_data'/f'seed{seed_id}'

SOURCES=('generate_vectors.py','generate_stage6_vectors.py','generate_stage14_vectors.py','generate_stage16_vectors.py')
BANKS=(('classifier_weights.mem',6760,8),('classifier_biases.mem',10,32),('kernel_weights.mem',36,8))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_words(name,n,bits=None):
    p=V/name
    if not p.is_file(): raise FileNotFoundError(f'Missing Stage21 Golden: {p}')
    lines=[s.strip() for s in p.read_text(encoding='ascii').splitlines() if s.strip()]
    if len(lines)!=n or any(not s or any(c not in '0123456789abcdefABCDEF' for c in s) for s in lines):
        raise ValueError(f'{name}: bad hex or word count (expected {n}, found {len(lines)})')
    if bits and any(len(s)>(bits+3)//4 for s in lines):
        raise ValueError(f'{name}: word width exceeds {bits} bits')
    return [int(s,16) for s in lines]


def write(name,vals,bits=16):
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/name
    p.write_text(''.join(f'{x&((1<<bits)-1):0{(bits+3)//4}X}\n' for x in vals),encoding='ascii')


def ensure_source_copy(force=False):
    dest=ORACLE/'python'
    dest.mkdir(parents=True,exist_ok=True)
    for name in SOURCES:
        orig=ROOT/'python'/name
        if not orig.is_file(): raise FileNotFoundError(f'Missing original Stage16 model: {orig}')
        dst=dest/name
        if dst.is_file() and not force and sha(orig)!=sha(dst):
            raise RuntimeError(f'Golden source changed relative to Stage21 copy: {name}. '
                               'Use --regenerate explicitly if the original was intentionally updated.')
        shutil.copy2(orig,dst)
    return dest


def find_mnist(explicit,allow_download):
    c=[Path(explicit)] if explicit else [ROOT/'python'/'mnist.npz',Path.home()/'.keras'/'datasets'/'mnist.npz', ROOT.parent/'mnist.npz']
    for path in c:
        if path.is_file():return path.resolve()
    if allow_download:
        from urllib.request import urlretrieve
        src='https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz'
        dest=ROOT/'python'/'mnist.npz'
        print('STAGE21: explicit download authorized',flush=True)
        urlretrieve(src,dest)
        return dest
    raise FileNotFoundError('MNIST mnist.npz missing; use --mnist-npz C:\\path\\mnist.npz or --download-mnist')


def get_dataset(npz):
    import numpy as np
    with np.load(npz,allow_pickle=False) as ds:
        xt,yt,xv,yv=ds['x_train'],ds['y_train'],ds['x_test'],ds['y_test']
        if xt.shape!=(60000,28,28) or yt.shape!=(60000,) or xv.shape!=(10000,28,28) or yv.shape!=(10000,):
            raise ValueError('Keras MNIST archive has wrong shapes')
        if xt.dtype!=np.uint8 or xv.dtype!=np.uint8:
            raise ValueError('MNIST images must be uint8 0..255')
        per=NTRAIN//10
        ids_train=[int(np.flatnonzero(yt==c)[r]) for r in range(per) for c in range(10)]
        ids_test=[int(np.flatnonzero(yv==c)[r]) for r in range(NVAL//10) for c in range(10)]
        train=(xt[ids_train]//4).tolist()
        val=(xv[ids_test]//4).tolist()
    trlabels=[i%10 for i in range(NTRAIN)]
    valabels=[i%10 for i in range(NVAL)]
    return train,trlabels,val,valabels,{
        'source':'real_Keras_MNIST', 'train_partition':'x_train', 'validation_partition':'x_test',
        'test_partition_used':True,'train_validation_disjoint':True,
        'train_indices':ids_train,'validation_indices':ids_test,
        'mnist_sha256':sha(npz),
    }


def generate(npz):
    target_py=ensure_source_copy(force=True)
    sys.path.insert(0,str(target_py))
    g16=importlib.import_module('generate_stage16_vectors')
    V.mkdir(parents=True,exist_ok=True)
    train,tl,val,vl,dataset=get_dataset(npz)
    if any(not(0<=p<=63) for img in train+val for row in img for p in row):
        raise ValueError('MNIST scaled pixels exceed x//4 unsigned 6-bit range')
    for i,(img,label) in enumerate(zip(train,tl)): g16.write_image(f's16_train{i}',img,label)
    for i,(img,label) in enumerate(zip(val,vl)): g16.write_image(f's16_val{i}',img,label)
    fc0=[g16.weight(c,i) for c in range(10) for i in range(676)]
    bias0=[(c-5)*13 for c in range(10)]
    conv0=[w for ker in g16.KERNELS for w in ker]
    if len(fc0)+len(bias0)+len(conv0)!=6806:raise ValueError('Unexpected parameter count')
    g16.wrhex(V/'classifier_weights.mem',fc0,8)
    g16.wrhex(V/'classifier_biases.mem',bias0,32)
    g16.wrhex(V/'kernel_weights.mem',conv0,8)
    g16.wrhex(V/'stage16_config.mem',[NTRAIN,NVAL,EPOCHS,CHECK_EVERY],32)
    orders=[]
    for epoch in range(EPOCHS):
        order=list(range(NTRAIN))
        random.Random(SEED+epoch*997).shuffle(order)
        orders.append(order)
    arms={}
    for mode in ('frozen','joint'):
        print(f'[S21 GOLDEN] computing {mode} arm',flush=True)
        arms[mode]=g16.run_arm(mode,train,tl,val,vl,orders,fc0,bias0,conv0,EPOCHS,CHECK_EVERY)
    if arms['frozen']['results'][0]!=arms['joint']['results'][0]:raise ValueError('Arms baseline does not match')
    meta={'format':'stage21_oracle_v1',
          'config':{'train':NTRAIN,'validation':NVAL,'epochs':EPOCHS,'checkpoint_every':CHECK_EVERY,
                    'label_order':'shuffle','epoch_orders':orders,'shuffle_seed':SEED,
                    'input':'x//4 signed int8','feature_format':'SIGNED 24-bit pooled features',
                    'learning_rule':'Stage6 sign-step +/-1, hinge margin=4','smoke':False},
          'dataset':dataset,'arms':arms,
          'model_source_sha256':{name:sha(target_py/name) for name in SOURCES}}
    (V/'stage21_metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print('[S21 GOLDEN] summaries:', {mode:([x['correct'] for x in a['results']],a['updates_total']) for mode,a in arms.items()},flush=True)


def validate_and_build(sample_per_class):
    m=json.loads((V/'stage21_metadata.json').read_text(encoding='utf-8'))
    c,d=m['config'],m['dataset']
    if any(c.get(k)!=v for k,v in {'train':NTRAIN,'validation':NVAL,'epochs':EPOCHS,
                                   'checkpoint_every':CHECK_EVERY,'label_order':'shuffle',
                                   'shuffle_seed':SEED,'input':'x//4 signed int8','smoke':False}.items()):
        raise ValueError('Stage21 metadata config mismatch')
    if (d.get('source'),d.get('train_partition'),d.get('validation_partition'),d.get('test_partition_used'),d.get('train_validation_disjoint')) != ('real_Keras_MNIST','x_train','x_test',True,True):
        raise ValueError('Stage21 must use real Keras MNIST x_train / heldout x_test')
    if len(d['train_indices'])!=NTRAIN or len(d['validation_indices'])!=NVAL:
        raise ValueError('MNIST index lengths wrong')
    orders=c['epoch_orders']
    for ep in range(EPOCHS):
        exp=list(range(NTRAIN))
        random.Random(SEED+ep*997).shuffle(exp)
        if orders[ep]!=exp or len(set(exp))!=NTRAIN:raise ValueError('Shuffle order mismatch')
    for name,n,bits in BANKS:
        read_words(name,n,bits)
        p=ROOT/'stage19_oracle'/'vectors'/name
        if not p.is_file() or sha(V/name)!=sha(p):
            raise ValueError(f'Initial parameters differ from proven Stage19 run: {name}')
    # Prior working design and initial banks are verified independently; do not
    # block Stage21 preparation on a Stage20 offline-validation command.
    for i in range(NTRAIN):
        read_words(f's16_train{i}_image.mem',196,32)
        if read_words(f's16_train{i}_label.mem',1,8)[0]!=i%10:raise ValueError('Bad train label')
    for i in range(NVAL):
        read_words(f's16_val{i}_image.mem',196,32)
        if read_words(f's16_val{i}_label.mem',1,8)[0]!=i%10:raise ValueError('Bad test label')
    all_modes={}
    for mode in ('frozen','joint'):
        arm=m['arms'][mode]
        acc=[r['correct'] for r in arm['results']]
        if len(acc)!=EPOCHS+1:raise ValueError('Incorrect number of epoch accuracies')
        updates=0
        for ep in range(EPOCHS+1):
            for i in range(NVAL):
                read_words(f's16_{mode}_epoch{ep}_val{i}_scores.mem',10,48)
                pred=read_words(f's16_{mode}_epoch{ep}_val{i}_digit.mem',1,8)[0]
                if not 0<=pred<=9:raise ValueError('Digit out of range')
            for bank,n,bits in [('fc',6760,8),('bias',10,32),('conv',36,8)]:
                read_words(f's16_{mode}_epoch{ep}_weights_{bank}.mem',n,bits)
        for step in range(NTRAIN*EPOCHS):
            idx=read_words(f's16_{mode}_step{step}_image_index.mem',1,8)[0]
            if idx!=orders[step//NTRAIN][step%NTRAIN]:
                raise ValueError(f'Wrong shuffle index in Golden step={step}: {idx}')
            pred=read_words(f's16_{mode}_step{step}_prediction.mem',1,8)[0]
            upd=read_words(f's16_{mode}_step{step}_update.mem',1,8)[0]
            if not 0<=pred<=9 or upd not in (0,1):raise ValueError('Bad step Golden')
            updates+=upd
        if updates!=arm['updates_total']:raise ValueError('Incorrect update count')
        idxs={0,1,2,675,676,6759}
        for digit in range(10):
            idxs.update(digit*676+(j*53+digit*7)%676 for j in range(sample_per_class))
        write(f'{mode}_initial_fc_indices.mem',sorted(idxs))
        write(f'{mode}_initial_fc_count.mem',[len(idxs)])
        prev=read_words('classifier_weights.mem',6760,8)
        for step in range(CHECK_EVERY-1,NTRAIN*EPOCHS,CHECK_EVERY):
            stem=f's16_{mode}_checkpoint{step}'
            fc=read_words(f'{stem}_fc.mem',6760,8)
            read_words(f'{stem}_bias.mem',10,32)
            read_words(f'{stem}_conv.mem',36,8)
            changed=[i for i,(a,b) in enumerate(zip(prev,fc)) if a!=b]
            sampled=set(idxs);sampled.update(changed[:40]);sampled.update(changed[-40:])
            if changed:sampled.update(changed[::max(1,len(changed)//40)][:40])
            sampled=sorted(sampled)
            write(f'{mode}_checkpoint{step}_fc_indices.mem',sampled)
            write(f'{mode}_checkpoint{step}_fc_count.mem',[len(sampled)])
            prev=fc
        if prev!=read_words(f's16_{mode}_epoch{EPOCHS}_weights_fc.mem',6760,8):
            raise ValueError('Final epoch bank does not match last checkpoint')
        write(f'{mode}_expected_accuracy.mem',acc+[updates])
        all_modes[mode]={'accuracy':acc,'updates':updates,'last_conv_changed':arm['final_conv_changed']}
    write('stage21_config.mem',[NTRAIN,NVAL,EPOCHS,CHECK_EVERY,6760,10,36])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'hardware_guard.txt').write_text(f'source=real_Keras_MNIST\ntrain=200\nvalidation=1000\nepochs=3\nshuffle={SEED}\npartition=x_test\n',encoding='ascii')
    manifest={'format':'stage21_golden_v1','source':'real_Keras_MNIST',
        'train':NTRAIN,'validation':NVAL,'epochs':EPOCHS,'checkpoint_every':CHECK_EVERY,
        'shuffle_seed':SEED,'train_partition':'x_train','validation_partition':'x_test',
        'modes':all_modes,'source_metadata_sha256':sha(V/'stage21_metadata.json'),
        'initial_bank_sha256':{name:sha(V/name) for name,_,_ in BANKS}}
    (OUT/'stage21_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    print('STAGE21 PREP PASS: Keras MNIST x_train=200, x_test=1000, 3 shuffled epochs, both modes',flush=True)
    for mode,v in all_modes.items():
        print(f"{mode}: accuracy={v['accuracy']}/1000 updates={v['updates']} conv_changed={v['last_conv_changed']}",flush=True)
    print(f'No FPGA command executed. Shuffle seed={SEED}. Stage18/19/20 and RTL/SOF unchanged.',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mnist-npz')
    ap.add_argument('--download-mnist',action='store_true')
    ap.add_argument('--seed',type=int,choices=SEED_IDS,required=True,help='0, 1 or 2. Independent Golden per shuffle seed')
    ap.add_argument('--regenerate',action='store_true',help='Explicitly rebuild one selected Stage21 Golden (never Stage19/20)')
    ap.add_argument('--sample-per-class',type=int,default=14)
    args=ap.parse_args()
    set_seed(args.seed)
    if not 1<=args.sample_per_class<=40:ap.error('--sample-per-class must be 1..40')
    log_dir=ROOT/'stage21_results'/f'seed{args.seed}'
    if args.regenerate and any((log_dir/f'{mode}_hardware_results.tsv').is_file() for mode in ('frozen','joint')):
        ap.error('A hardware result log already exists for this seed. Do not regenerate its Golden; protect the completed experiment.')
    if args.regenerate or not (V/'stage21_metadata.json').exists():
        path=find_mnist(args.mnist_npz,args.download_mnist)
        print(f'STAGE21: generating independent Python Golden; MNIST_SHA256={sha(path)}',flush=True)
        if V.exists():shutil.rmtree(V)
        V.mkdir(parents=True,exist_ok=True)
        generate(path)
    else:
        print('STAGE21: reusing existing isolated Golden; validating content.',flush=True)
        ensure_source_copy()
    validate_and_build(args.sample_per_class)


if __name__=='__main__':main()
