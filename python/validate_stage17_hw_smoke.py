#!/usr/bin/env python3
"""Static smoke vector validation only. Never claims FPGA verification."""
import json
from pathlib import Path
from generate_stage6_vectors import V, features,predict
from generate_stage17_hw_smoke import signed_hex,read_image

def main():
    meta=json.loads((V/'stage17'/'stage17_metadata.json').read_text())
    assert meta['train_count']==1 and meta['val_count']==2
    assert len(meta['sample_fc_indices'])>=25
    for mode in ('frozen','joint'):
        fc=signed_hex(f'stage17/{mode}_after1_fc.mem',8)
        bias=signed_hex(f'stage17/{mode}_after1_bias.mem',32)
        conv=signed_hex(f'stage17/{mode}_after1_conv.mem',8)
        assert (len(fc),len(bias),len(conv))==(6760,10,36)
        for i in range(2):
            im=read_image(f's16_val{i}_image.mem')
            f,_,_=features(im,conv)
            scores,pred=predict(f,fc,bias)
            assert scores==signed_hex(f'stage17/{mode}_after_val{i}_scores.mem',48)
            assert pred==signed_hex(f'stage17/{mode}_after_val{i}_pred.mem',8)[0]
    print('STAGE17 PYTHON ORACLE STATIC VALIDATION: PASS (NO FPGA CLAIM)')
if __name__=='__main__':main()
