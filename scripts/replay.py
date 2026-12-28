"""CPU replay of all five categories. No model weights or network access required."""
from pathlib import Path
import importlib, argparse, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.ndimage import label
base=importlib.import_module('06_guided_fusion')
ROOT=Path(__file__).resolve().parents[1]
CATS=base.CATEGORIES
METRICS=['image_AUROC_map_top5','image_AP_map_top5','image_F1max_map_top5','pixel_AUROC','pixel_AP','pixel_F1max','AUPRO_0.30']

def load(cat):
    df=pd.read_csv(ROOT/'records/winclip_4shot_predictions.csv')
    df=df.loc[df.category==cat].reset_index(drop=True)
    keys=(df.defect_type+'/'+df.image).to_numpy()
    assert len(set(keys))==len(keys) and (df.seed==42).all()
    folder=ROOT/'data'/'maps'
    with np.load(folder/f'{cat}_winclip.npz',allow_pickle=False) as z:
        assert np.array_equal(keys,z['keys'])
        w=z['winclip']
    with np.load(folder/f'{cat}_texture.npz',allow_pickle=False) as z:
        assert np.array_equal(keys,z['keys'])
        l,t,d=[z[n] for n in ['dste_lbp','dste_direction','dste_combined']]
    with np.load(folder/f'{cat}_gt.npz',allow_pickle=False) as z:
        assert np.array_equal(keys,z['keys'])
        y=z['masks']
    for a in (w,l,t,d,y):
        assert a.shape==(len(df),240,240) and np.isfinite(a).all() and a.min()>=-1e-6 and a.max()<=1+1e-6
    assert np.allclose(.67*l+.33*t,d,rtol=0,atol=1e-6)
    assert (df.defect_pixels==y.sum(axis=(1,2))).all() and (df.label==(df.defect_pixels>0)).all()
    return df,w,l,t,d,y

def variants(w,l,t,d,r):
    def add(z,gate=1.):
        return np.clip(w+.1*z*gate*(1-w),0,1).astype('float32')
    yield 'WinCLIP',w
    yield 'DSTE_LBP',l
    yield 'DSTE_Direction',t
    yield 'DSTE_Combined',d
    yield 'Mean',.5*w+.5*d
    for k,z in [('LBP',l),('Direction',t),('Combined',d)]:
        yield 'Fixed_'+k,add(z)
    yield 'Agreement',add(d,2*np.minimum(l,t)/(l+t+1e-8))
    for k,z in [('LBP',l),('Direction',t),('Combined',d)]:
        yield 'Guided_'+k,add(z,r)
    # Post hoc spatial controls. Neither changes W, beta or the gate.
    yield 'Control_rot180',add(d[:,::-1,::-1],r)
    yield 'Control_mean',add(d.mean(axis=(1,2),keepdims=True),r)

def run(job):
    cat,out,quick=job
    df,w,l,t,d,y=load(cat)
    s=df[['category','seed','defect_type','image','label','defect_pixels','anomaly_score']].copy()
    gates=[base.winclip_candidate_gate(x) for x in w]
    r=np.stack([z[0] for z in gates])
    s['q90'],s['q99'],s['fallback']=zip(*(z[1:] for z in gates))
    s['gate_mean']=r.mean((1,2))
    s['gate_positive']=(r>0).mean((1,2))
    s['gate_one']=(r>=1).mean((1,2))
    s['gt_in_gate']=((r>0)*y).sum((1,2))
    rows=[]
    for name,a in variants(w,l,t,d,r):
        if quick and name not in ['WinCLIP','Guided_Combined']:continue
        scores=np.array([base.top_fraction_mean(x) for x in a])
        s[name]=scores
        if name in ('WinCLIP','Guided_Combined','Control_rot180','Control_mean'):
            s['ap_'+name]=[average_precision_score(b.ravel(),x.ravel()) if b.any() else np.nan for b,x in zip(y,a)]
        if name=='Guided_Combined':
            s['gain_gt']=((a-w)*y).sum((1,2),dtype='float64')
            s['gain_total']=(a-w).sum((1,2),dtype='float64')
            assert np.all(a>=w) and np.all((a-w)[r==0]==0)
        if quick:continue
        row=base.evaluate_variant(name,df.label.to_numpy(),scores,y,a)
        row.update(category=cat,images=len(df))
        rows.append(row)
        print(cat,name,round(row['pixel_AP'],6),flush=True)
    return s,rows

def diagnostics(s,out):
    details=[]; summary=[]; boot=[];rng=np.random.default_rng(42)
    for cat,x in s.groupby('category',sort=True):
        pos=x[x.label==1]; neg=x[x.label==0]
        w,g=[pos[m].to_numpy()[:,None]-neg[m].to_numpy() for m in ['WinCLIP','Guided_Combined']]
        assert (w!=0).all() and (g!=0).all()
        lost=(w>0)&(g<0);won=(w<0)&(g>0)
        for j,(_,a) in enumerate(neg.iterrows()):
            details.append([cat,a.image,a.WinCLIP,a.Guided_Combined,int(lost[:,j].sum()),int(won[:,j].sum())])
        diff=(pos.ap_Guided_Combined-pos.ap_WinCLIP).to_numpy()
        draws=rng.choice(diff,size=(5000,len(diff)),replace=True).mean(1)
        boot.append(draws)
        summary.append([cat,len(pos),len(neg),w.size,(w<0).sum(),(g<0).sum(),lost.sum(),won.sum(),
                        (neg.Guided_Combined-neg.WinCLIP).mean(),(pos.Guided_Combined-pos.WinCLIP).mean(),
                        pos.gt_in_gate.sum()/pos.defect_pixels.sum(),x.gain_gt.sum()/x.gain_total.sum(),
                        (diff>0).sum(),(diff==0).sum(),(diff<0).sum(),diff.mean(),*np.percentile(draws,[2.5,97.5])])
    pd.DataFrame(details,columns='category good_image winclip guided lost won'.split()).to_csv(out/'normal_pairs.csv',index=False)
    b=pd.DataFrame(summary,columns='category abnormal normal pairs wrong_before wrong_after lost won delta_normal delta_abnormal gate_recall gain_share better equal worse mean_delta_ap ci025 ci975'.split())
    b.to_csv(out/'diagnostics.csv',index=False)
    (out/'bootstrap.json').write_text(json.dumps(dict(seed=42,replicates=5000,statistic='macro mean of within-defect-image paired AP differences',estimate=b.mean_delta_ap.mean(),interval=np.percentile(np.mean(boot,axis=0),[2.5,97.5]).tolist()),indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--quick',action='store_true',help='Only paired image diagnostics, no pooled pixel metrics')
    p.add_argument('--jobs',type=int,choices=[1,2,3],default=1)
    p.add_argument('--out',type=Path,default=ROOT/'replay_out')
    args=p.parse_args()
    out=args.out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    jobs=[(cat,out,args.quick) for cat in CATS]
    if args.jobs>1:
        with ProcessPoolExecutor(args.jobs) as pool:results=list(pool.map(run,jobs))
    else:results=list(map(run,jobs))
    s=pd.concat([x[0] for x in results],ignore_index=True)
    assert len(s)==515 and s.fallback.sum()==1
    s.to_csv(out/'scores.csv',index=False)
    diagnostics(s,out)
    if not args.quick:
        a=pd.DataFrame([row for _,rows in results for row in rows])
        a.to_csv(out/'by_category.csv',index=False)
        b=a.groupby('variant',sort=False)[METRICS].mean()
        b.to_csv(out/'macro.csv')
        print(b.round(6).to_string())
        ref=ROOT/'records'/'macro.csv'
        if ref.exists():
            expected=pd.read_csv(ref,index_col=0).loc[b.index,METRICS]
            np.testing.assert_allclose(b.values,expected.values,atol=2e-6,rtol=0)
    print('PASS',out)
if __name__=='__main__':main()
