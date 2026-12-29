#!/usr/bin/env python3
"""Stage21 independent TSV verifier and Frozen/Joint comparison report.
Examines completed System Console logs and stored Python Golden; does not access FPGA.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

ROOT=Path(__file__).resolve().parents[1]
NTRAIN,NVAL,EPOCHS,CHECK_EVERY=200,1000,3,25
SEED_IDS=(0,1,2)
BASE_SEED=20261227
V=DATA=RESULTS=None

def set_seed(seed):
    global V,DATA,RESULTS
    if seed not in SEED_IDS:raise ValueError('seed must be 0, 1 or 2')
    V=ROOT/'stage21_oracle'/f'seed{seed}'/'vectors'
    DATA=ROOT/'stage21_data'/f'seed{seed}'
    RESULTS=ROOT/'stage21_results'/f'seed{seed}'



def read1(rel):
    p=V/rel
    lines=[s.strip() for s in p.read_text(encoding='ascii').splitlines() if s.strip()]
    if len(lines)!=1:raise ValueError(f'{p} expected one hex value')
    return int(lines[0],16)


def rows_tsv(path):
    if not path.is_file(): raise FileNotFoundError(path)
    rows=[line.split('\t') for line in path.read_text(encoding='utf8').splitlines() if line.strip()]
    if any(not r[0] for r in rows):raise ValueError('Blank TSV record type')
    return rows


def eq(actual,expected,where):
    if actual!=expected:raise AssertionError(f'{where}: actual={actual!r}, expected={expected!r}')


SEED_ID=0

def load_manifest():
    p=DATA/'stage21_manifest.json'
    m=json.loads(p.read_text(encoding='utf8'))
    for k,v in [('source','real_Keras_MNIST'),('train',200),('validation',1000),('epochs',3),
                ('checkpoint_every',25),('shuffle_seed',BASE_SEED+100003*SEED_ID),('train_partition','x_train'),('validation_partition','x_test')]:
        eq(m.get(k),v,f'manifest {k}')
    meta_path=V/'stage21_metadata.json'
    eq(hashlib.sha256(meta_path.read_bytes()).hexdigest(),m['source_metadata_sha256'],'metadata sha256')
    for name,h in m['initial_bank_sha256'].items():
        eq(hashlib.sha256((V/name).read_bytes()).hexdigest(),h,f'initial {name} sha256')
    return m


def check(mode,manifest):
    p=RESULTS/f'{mode}_hardware_results.tsv'
    r=rows_tsv(p)
    eq(r[0],['FORMAT','stage21_generalization_v1'],'log format')
    eq(r[1],['MODE',mode],'log mode')
    eq(r[2],['SEED',str(SEED_ID),str(BASE_SEED+100003*SEED_ID)],'seed identity')
    eq(r[3],['STATUS','STARTED'],'log initial state')
    eq(r[-1],['STATUS','PASS'],'log completed')
    eq(len([x for x in r if x[0]=='STATUS']),2,'status record count')
    eq([x for x in r if x[0]=='INIT'],[['INIT',mode,'6806',str(int(mode=='joint'))]],'FPGA init')
    initial=[x for x in r if x[0]=='INITIAL_READBACK']
    eq(len(initial),1,'initial readback count')
    if list(map(int,initial[0][1:]))!=[int(initial[0][1]),10,36] or int(initial[0][1])<100:
        raise AssertionError('Insufficient initial bank readback')
    exp=manifest['modes'][mode]
    accuracy=list(exp['accuracy'])
    evals=[x for x in r if x[0]=='EVAL']
    lat=[x for x in r if x[0]=='EVAL_LATENCY']
    eq(len(evals),NVAL*(EPOCHS+1),'total eval rows')
    eq(len(lat),len(evals),'total latency rows')
    fw_epochs=[];fc_epochs=[];fw_all=[];fc_all=[]
    for ep in range(EPOCHS+1):
        fw=[];fc=[];found_acc=0
        for i in range(NVAL):
            row=evals[ep*NVAL+i]
            if len(row)!=6:raise AssertionError(f'malformed EVAL row ep={ep} i={i}')
            label=read1(f's16_val{i}_label.mem')
            predicted=read1(f's16_{mode}_epoch{ep}_val{i}_digit.mem')
            eq(list(map(int,row[1:])),[ep,i,label,predicted,int(label==predicted)],f'EVAL ep={ep} i={i}')
            found_acc+=int(label==predicted)
            row=lat[ep*NVAL+i]
            eq(len(row),6,f'EVAL_LATENCY ep={ep} i={i}')
            e,idx,fw_c,fc_c,host_ms=list(map(int,row[1:]))
            eq([e,idx],[ep,i],f'EVAL_LATENCY index ep={ep} i={i}')
            if not 0<fw_c<=100000 or not 0<fc_c<=100000 or host_ms<0:
                raise AssertionError(f'EVAL_LATENCY out of bounds ep={ep} i={i}')
            fw.append(fw_c);fc.append(fc_c)
        eq(found_acc,accuracy[ep],f'accuracy ep={ep}')
        fw_epochs.append(fw);fc_epochs.append(fc)
        fw_all+=fw;fc_all+=fc
    accuracy_rows=[x for x in r if x[0]=='ACCURACY']
    eq(len(accuracy_rows),EPOCHS+1,'accuracy row count')
    for ep,row in enumerate(accuracy_rows):
        eq(list(map(int,row[1:])),[ep,accuracy[ep],NVAL],f'ACCURACY ep={ep}')
    inference=[x for x in r if x[0]=='INFERENCE_SUMMARY']
    eq(len(inference),EPOCHS+1,'inference summary count')
    for ep,row in enumerate(inference):
        eq(len(row),8,f'INFERENCE_SUMMARY fields ep={ep}')
        vals=list(map(int,row[1:]))
        fw,fc=fw_epochs[ep],fc_epochs[ep]
        eq(vals,[ep,sum(fw),sum(fc),min(fw),max(fw),min(fc),max(fc)],f'INFERENCE_SUMMARY ep={ep}')
    trains=[x for x in r if x[0]=='TRAIN']
    eq(len(trains),NTRAIN*EPOCHS,'train row count')
    total_updates=total_cycles=0
    updates_each=[0]*EPOCHS
    cycle_each=[0]*EPOCHS
    for step,row in enumerate(trains):
        eq(len(row),8,f'TRAIN field count step={step}')
        idx=read1(f's16_{mode}_step{step}_image_index.mem')
        label=read1(f's16_train{idx}_label.mem')
        pred=read1(f's16_{mode}_step{step}_prediction.mem')
        upd=read1(f's16_{mode}_step{step}_update.mem')
        eq(list(map(int,row[1:6])),[step,idx,label,pred,upd],f'TRAIN step={step}')
        c,wall=int(row[6]),int(row[7])
        if not 0<c<500000 or wall<0:raise AssertionError(f'TRAIN cycles/wall illegal step={step}')
        total_updates+=upd;total_cycles+=c
        updates_each[step//NTRAIN]+=upd
        cycle_each[step//NTRAIN]+=c
    eq(total_updates,exp['updates'],'update total')
    checkpoints=[x for x in r if x[0]=='CHECKPOINT']
    for row in checkpoints:
        eq(len(row),5,'CHECKPOINT fields')
        step,nfc,nb,nc=list(map(int,row[1:]))
        if step not in range(CHECK_EVERY-1,NTRAIN*EPOCHS,CHECK_EVERY) or not 100<=nfc<=6760 or nb!=10 or nc!=36:
            raise AssertionError(f'invalid checkpoint {row}')
    settings=[x for x in r if x[0]=='FULL_EPOCH_READBACK']
    eq(len(settings),1,'FULL_EPOCH_READBACK count')
    full=bool(int(settings[0][1]))
    if full:
        for step in (NTRAIN-1,2*NTRAIN-1,3*NTRAIN-1):
            eq(len([row for row in checkpoints if int(row[1])==step and int(row[2])==6760]),1,f'full readback step={step}')
    epoch_summaries=[x for x in r if x[0]=='EPOCH_SUMMARY']
    eq(len(epoch_summaries),EPOCHS,'epoch summaries count')
    for ep,row in enumerate(epoch_summaries,1):
        eq(len(row),6,f'epoch fields ep={ep}')
        values=list(map(int,row[1:]))
        eq(values[:4],[ep,accuracy[ep],updates_each[ep-1],cycle_each[ep-1]],f'epoch summary {ep}')
        if values[4]<0:raise AssertionError(f'negative epoch host ms at {ep}')
    sums=[x for x in r if x[0]=='SUMMARY']
    eq(len(sums),1,'SUMMARY count')
    summary=list(map(int,sums[0][1:]))
    eq(len(summary),6,'SUMMARY fields')
    eq(summary[:4],[accuracy[0],accuracy[-1],total_updates,total_cycles],'SUMMARY metrics')
    if summary[4]<0 or summary[5]<0: raise AssertionError('Negative host timings')
    result={
        'mode':mode,'accuracy':accuracy,'train_ops':NTRAIN*EPOCHS,'updates':total_updates,
        'updates_each':updates_each,'engine_cycles':total_cycles,'cycles_each':cycle_each,
        'engine_ms_at_50MHz':round(total_cycles/50000.0,3),
        'host_total_ms':summary[-1],'full_epoch_readback':full,
        'inference_forward_mean_cycles':round(mean(fw_all),3),
        'inference_forward_median_cycles':median(fw_all),
        'inference_fc_mean_cycles':round(mean(fc_all),3),
        'inference_fc_median_cycles':median(fc_all),
        'inference_forward_mean_by_epoch':[round(mean(x),3) for x in fw_epochs],
        'inference_fc_mean_by_epoch':[round(mean(x),3) for x in fc_epochs],
        'test_set':{'source':'Keras MNIST x_test','count':NVAL},
    }
    print(f'STAGE21 PHYSICAL LOG VALIDATION: PASS mode={mode} test_accuracy={accuracy}/1000 updates={total_updates} cycles={total_cycles} full_epoch={full}',flush=True)
    return result


def report(both):
    a=both['frozen'];b=both['joint']
    def pct(arr,i):return f'{100*arr[i]/NVAL:.1f}%'
    out=['# CNN V11 Stage 21 — Hardware Training & Held-out Test',
         '', '> These numbers are sourced from completed System Console logs, verified against the staged Python Golden.',
         '> The Python validator does not access the physical FPGA. Results are for **1000 samples of x_test**, not full 10,000-image MNIST accuracy.',
         '', f'## Seed {SEED_ID}: accuracy by epoch (1000 Keras MNIST x_test images)', '',
         '| Epoch | Frozen | Joint |','|---:|---:|---:|']
    for ep in range(4):out.append(f'| {ep} | {pct(a["accuracy"],ep)} | {pct(b["accuracy"],ep)} |')
    out.extend(['','## Compute cost (trained on same 200 x_train images, shuffled 3 epochs)','','| Metric | Frozen | Joint |','|---|---:|---:|',
                f'| TRAIN operations | 600 | 600 |',
                f'| Parameter updates | {a["updates"]} | {b["updates"]} |',
                f'| Total TRAIN cycles | {a["engine_cycles"]:,} | {b["engine_cycles"]:,} |',
                f'| TRAIN engine time @50MHz | {a["engine_ms_at_50MHz"]:.3f} ms | {b["engine_ms_at_50MHz"]:.3f} ms |',
                f'| Forward mean cycles (EVAL) | {a["inference_forward_mean_cycles"]:.2f} | {b["inference_forward_mean_cycles"]:.2f} |',
                f'| FC mean cycles (EVAL) | {a["inference_fc_mean_cycles"]:.2f} | {b["inference_fc_mean_cycles"]:.2f} |',
                '',f'TRAIN compute cycle ratio (Joint/Frozen): **{b["engine_cycles"]/a["engine_cycles"]:.3f}x**.',
                '', 'The Forward and FC counters are separate engine counters and **must not be added and called end-to-end latency** without a verified timing specification. JTAG staging is excluded.',
                '', '## Verification context', '',
                f'Both arms start from identical 6,806 initial parameters. Frozen disables Conv parameter updates; Joint enables them. Stage21 tests shuffled order (reproducible seed {BASE_SEED+100003*SEED_ID}) and a held-out x_test partition. Sample size is insufficient for asserting small improvements as statistically significant.',
                'Full-epoch readback is logged at steps 199, 399 and 599 when enabled.',
                ''])
    (RESULTS/'stage21_report.md').write_text('\n'.join(out),encoding='utf8')
    with (RESULTS/'stage21_learning_curve.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f);w.writerow(['epoch','frozen_correct','joint_correct','validation_samples'])
        for ep in range(4):w.writerow([ep,a['accuracy'][ep],b['accuracy'][ep],NVAL])
    print(f'STAGE21 BOTH MODES: LOGS VERIFIED; report=stage21_results/seed{SEED_ID}/stage21_report.md',flush=True)


def aggregate_all():
    """Compare three independent training order runs; the same 1000 test images are reused.
    Do NOT treat the repeated test sets as 3000 independent examples."""
    from statistics import stdev
    records={}
    per_seed=[]
    for sid in SEED_IDS:
        global SEED_ID
        SEED_ID=sid
        set_seed(sid)
        m=load_manifest()
        arms={mode:check(mode,m) for mode in ('frozen','joint')}
        records[sid]=arms
        f=arms['frozen']['accuracy'][-1]
        j=arms['joint']['accuracy'][-1]
        # Paired predictions on same held-out images for this seed.
        fwins=jwins=both=neither=0
        for i in range(NVAL):
            label=read1(f's16_val{i}_label.mem')
            fp=read1(f's16_frozen_epoch{EPOCHS}_val{i}_digit.mem')
            jp=read1(f's16_joint_epoch{EPOCHS}_val{i}_digit.mem')
            f_ok=fp==label;j_ok=jp==label
            if f_ok and j_ok:both+=1
            elif f_ok:fwins+=1
            elif j_ok:jwins+=1
            else:neither+=1
        assert f==both+fwins and j==both+jwins
        per_seed.append({'seed':sid,'frozen_correct':f,'joint_correct':j,'frozen_only':fwins,
                         'joint_only':jwins,'both_correct':both,'both_wrong':neither,
                         'frozen_train_cycles':arms['frozen']['engine_cycles'],
                         'joint_train_cycles':arms['joint']['engine_cycles'],
                         'frozen_updates':arms['frozen']['updates'],'joint_updates':arms['joint']['updates']})
    out_dir=ROOT/'stage21_results';out_dir.mkdir(parents=True,exist_ok=True)
    (out_dir/'stage21_multiseed_summary.json').write_text(json.dumps({'seed_results':per_seed},indent=2)+'\n',encoding='utf8')
    with (out_dir/'stage21_multiseed_summary.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(per_seed[0]));w.writeheader();w.writerows(per_seed)
    f_pct=[r['frozen_correct']/NVAL*100 for r in per_seed]
    j_pct=[r['joint_correct']/NVAL*100 for r in per_seed]
    delta=[j-f for j,f in zip(j_pct,f_pct)]
    md=['# CNN V11 — Stage 21 multiseed hardware benchmark', '',
        '> Verified from System Console logs against independent per-seed Python Golden.',
        '> These are 3 independent shuffle orders on the SAME 1000 MNIST x_test images.',
        '> The 3000 repeated evaluations must NOT be interpreted as 3000 independent test samples.',
        '', '| Seed | Frozen | Joint | Joint–Frozen | Joint-only correct | Frozen-only correct | Joint/Frozen TRAIN cycles |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for r in per_seed:
        d=(r['joint_correct']-r['frozen_correct'])/10
        ratio=r['joint_train_cycles']/r['frozen_train_cycles']
        md.append(f"| {r['seed']} | {r['frozen_correct']/10:.1f}% | {r['joint_correct']/10:.1f}% | {d:+.1f} pp | {r['joint_only']} | {r['frozen_only']} | {ratio:.3f}x |")
    md.extend(['',f"Mean Frozen accuracy: **{mean(f_pct):.2f}%** (SD across shuffle seeds {stdev(f_pct):.2f} pp).",
               f"Mean Joint accuracy: **{mean(j_pct):.2f}%** (SD {stdev(j_pct):.2f} pp).",
               f"Mean paired difference Joint–Frozen: **{mean(delta):+.2f} percentage points** (SD {stdev(delta):.2f}).",
               '', 'This comparison is exploratory; three shuffle orders do not establish a robust population-level effect.',
               'Forward and FC counters are separate and are not a measured end-to-end latency. JTAG wall time is recorded independently.',
               'A true hardware end-to-end cycle counter requires a new instrumented RTL/SOF design.', ''])
    (out_dir/'stage21_multiseed_report.md').write_text('\n'.join(md),encoding='utf8')
    print('STAGE21 ALL 3 SEEDS: BOTH MODES PHYSICAL LOGS VERIFIED')
    print(f'Frozen accuracy = {f_pct}; Joint accuracy = {j_pct}; mean difference = {mean(delta):+.2f} pp')
    print('Report: stage21_results/stage21_multiseed_report.md')
    print('Note: verifies System Console logs; Python does not access the FPGA.')


def main():
    global SEED_ID
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,choices=SEED_IDS,help='0, 1 or 2')
    ap.add_argument('--mode',choices=('frozen','joint','both'))
    ap.add_argument('--all',action='store_true',help='Verify ALL seeds in BOTH modes and compare results')
    args=ap.parse_args()
    if args.all:
        if args.seed is not None or args.mode is not None:ap.error('--all cannot be combined with --seed or --mode')
        aggregate_all();return
    if args.seed is None or args.mode is None:ap.error('Use --seed N --mode frozen|joint|both, or --all')
    SEED_ID=args.seed
    set_seed(args.seed)
    manifest=load_manifest()
    modes=['frozen','joint'] if args.mode=='both' else [args.mode]
    checked={mode:check(mode,manifest) for mode in modes}
    RESULTS.mkdir(parents=True,exist_ok=True)
    summary=RESULTS/'stage21_validated_summary.json'
    old={}
    if summary.is_file():
        try:old=json.loads(summary.read_text(encoding='utf8'))
        except (OSError,ValueError):pass
    old.update(checked)
    summary.write_text(json.dumps(old,indent=2)+'\n',encoding='utf8')
    if len(modes)==2:report(checked)
    print('Note: validates System Console logs against Golden; does NOT independently read FPGA.',flush=True)


if __name__=='__main__':main()
