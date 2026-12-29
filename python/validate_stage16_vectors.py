#!/usr/bin/env python3
"""Offline Stage16 sanity check. Does not claim RTL correctness."""
import argparse,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];V=ROOT/'vectors'

def mem(stem,n):
    path=V/stem
    assert path.is_file(),f'Missing {path}'
    values=[int(x,16) for x in path.read_text(encoding='ascii').splitlines()]
    assert len(values)==n,(path,len(values),n)
    return values

def digest(values):
    return hashlib.sha256(','.join(map(str,values)).encode('ascii')).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--allow-fixture',action='store_true')
    args=ap.parse_args()
    meta=json.loads((V/'stage16_metadata.json').read_text(encoding='utf-8'))
    cfg=meta['config'];src=meta['dataset']
    nt,nv,ep,cp=(cfg[k] for k in ('train','validation','epochs','checkpoint_every'))
    assert (nt,nv,ep,cp) in ((20,10,1,5),(100,100,3,25))
    assert mem('stage16_config.mem',4)==[nt,nv,ep,cp]
    assert cfg['frozen_csr']==0 and cfg['joint_csr']==1
    assert src['source']=='real_Keras_MNIST' or (args.allow_fixture and src['source']=='SYNTHETIC_FIXTURE_NOT_MNIST')
    if src['source']=='real_Keras_MNIST':
        trids,valids=src['train_indices'],src['validation_indices']
        assert len(set(trids))==nt and len(set(valids))==nv
        assert set(trids).isdisjoint(valids) and src['train_validation_disjoint']
        assert src['train_partition']=='x_train' and src['validation_partition']=='x_train'
        assert src['test_partition_used'] is False
    fc=mem('classifier_weights.mem',6760)
    bias=mem('classifier_biases.mem',10)
    conv=mem('kernel_weights.mem',36)
    assert digest([v-256 if v&128 else v for v in fc])==meta['initial_digest']['fc']
    assert digest([v-(1<<32) if v&(1<<31) else v for v in bias])==meta['initial_digest']['bias']
    assert digest([v-256 if v&128 else v for v in conv])==meta['initial_digest']['conv']
    for stem,count in (('s16_train',nt),('s16_val',nv)):
        for i in range(count):
            mem(f'{stem}{i}_image.mem',196)
            assert mem(f'{stem}{i}_label.mem',1)==[i%10]
    orders=cfg['epoch_orders']
    assert len(orders)==ep
    for order in orders:assert sorted(order)==list(range(nt))
    assert set(meta['arms'])=={'frozen','joint'}
    for mode,arm in meta['arms'].items():
        tag='s16_'+mode
        results=arm['results']
        assert len(results)==ep+1
        assert len(arm['checkpoints'])==(nt*ep)//cp
        updates=0
        for step in range(nt*ep):
            assert mem(f'{tag}_step{step}_image_index.mem',1)==[orders[step//nt][step%nt]]
            mem(f'{tag}_step{step}_prediction.mem',1)
            updated=mem(f'{tag}_step{step}_update.mem',1)[0]
            assert updated in (0,1)
            updates+=updated
            if (step+1)%cp==0:
                cp_info=arm['checkpoints'][step//cp]
                assert cp_info['global_step']==step and cp_info['updates_so_far']==updates
                mem(f'{tag}_checkpoint{step}_fc.mem',6760)
                mem(f'{tag}_checkpoint{step}_bias.mem',10)
                cv=mem(f'{tag}_checkpoint{step}_conv.mem',36)
                assert cp_info['conv_changed']==sum(a!=b for a,b in zip(cv,conv))
                if mode=='frozen':assert cv==conv
        assert updates==arm['updates_total']
        assert arm['final_conv_changed']==arm['checkpoints'][-1]['conv_changed']
        assert arm['best_validation_epoch']==max(range(ep+1),key=lambda e:results[e]['correct'])
        for epoch,r in enumerate(results):
            assert r['epoch']==epoch and r['total']==nv
            assert len(r['predictions'])==nv and sum(r['histogram'])==nv
            assert len(r['confusion'])==10 and all(len(row)==10 for row in r['confusion'])
            assert sum(sum(row) for row in r['confusion'])==nv
            assert r['correct']==sum(r['confusion'][i][i] for i in range(10))
            assert 0<=r['zero_features']<=nv and 1<=r['unique_features']<=nv
            for name,n in (('fc',6760),('bias',10),('conv',36)):
                mem(f'{tag}_epoch{epoch}_weights_{name}.mem',n)
            for i,pred in enumerate(r['predictions']):
                mem(f'{tag}_epoch{epoch}_val{i}_scores.mem',10)
                assert mem(f'{tag}_epoch{epoch}_val{i}_digit.mem',1)==[pred]
    assert meta['arms']['frozen']['results'][0]==meta['arms']['joint']['results'][0]
    assert meta['arms']['frozen']['final_conv_changed']==0
    print(f'STAGE16 PYTHON VECTOR CHECK PASSED source={src["source"]} train={nt} valid={nv} epochs={ep}')
    for mode,arm in meta['arms'].items():
        print(f' {mode}: accuracy={[r["correct"] for r in arm["results"]]} / {nv}, updates={arm["updates_total"]}')
    print('This is Python-vector validation, NOT ModelSim verification.')

if __name__=='__main__':main()
