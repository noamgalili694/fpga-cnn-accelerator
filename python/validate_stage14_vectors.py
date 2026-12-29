#!/usr/bin/env python3
"""Validate Stage14 generated memory file shapes and MNIST provenance."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
V=ROOT/'vectors'
def n(path,lines):
    assert path.exists(),f'Missing {path}'
    data=path.read_text(encoding='ascii').splitlines()
    assert len(data)==lines,(str(path),len(data),lines)
    for row in data:int(row,16)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--allow-fixture',action='store_true')
    args=p.parse_args()
    meta=json.loads((V/'stage8_metadata.json').read_text())
    assert meta['dataset']['source']=='real_Keras_MNIST' or (args.allow_fixture and meta['dataset']['source']=='SYNTHETIC_FIXTURE_NOT_MNIST')
    assert meta['config']['train']==20 and meta['config']['test']==10 and meta['config']['epochs']==2
    for base,lines in [('classifier_weights.mem',6760),('classifier_biases.mem',10),('kernel_weights.mem',36)]: n(V/base,lines)
    for i in range(20):
        n(V/f's8_train{i:d}_image.mem',196)
        n(V/f's8_train{i:d}_label.mem',1)
        assert int((V/f's8_train{i:d}_label.mem').read_text().strip(),16)==i%10
    for i in range(10):
        n(V/f's8_eval{i:d}_image.mem',196)
        n(V/f's8_eval{i:d}_label.mem',1)
        assert int((V/f's8_eval{i:d}_label.mem').read_text().strip(),16)==i
    for step in range(40):
        n(V/f's8_step{step:d}_prediction.mem',1)
        n(V/f's8_step{step:d}_image_index.mem',1)
        n(V/f's8_step{step:d}_update.mem',1)
        if step%5==4:
            n(V/f's8_checkpoint{step:d}_fc.mem',6760)
            n(V/f's8_checkpoint{step:d}_bias.mem',10)
            n(V/f's8_checkpoint{step:d}_conv.mem',36)
    for e in range(3):
        for i in range(10):
            n(V/f's8_epoch{e}_eval{i:d}_scores.mem',10)
            n(V/f's8_epoch{e}_eval{i:d}_digit.mem',1)
    assert len(meta['results'])==3 and len(meta['checkpoints'])==8
    assert meta['config']['label_order'] in ('shuffle','cyclic')
    for ep,order in enumerate(meta['config']['epoch_orders']):
        assert sorted(order)==list(range(20))
        for off,idx in enumerate(order):
            path=V/f's8_step{ep*20+off:d}_image_index.mem'
            assert int(path.read_text().strip(),16)==idx
    assert len(meta['config']['epoch_orders'])==2
    print('STAGE14 VECTOR FORMAT AND PROVENANCE PASS:',meta['dataset']['source'])
    print('Golden eval results:',[(x['epoch'],x['correct']) for x in meta['results']])
if __name__=='__main__':main()
