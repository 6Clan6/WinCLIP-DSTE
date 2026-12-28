"""From the repository root run python scripts/analyze_defects.py --out defect_out.
Uses the original project's scripts, cached arrays and records. Does not train or download.
"""
import sys, argparse, random
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,default=Path.cwd())
    parser.add_argument('--out',type=Path,default=Path('defect_out'))
    args=parser.parse_args()
    root=args.project.resolve()
    sys.path.insert(0,str(root/'scripts'))
    from replay import load, base, CATS
    h=pd.read_csv(root/'records/heatmap_integrity_detail.csv')
    a=pd.read_csv(root/'records/scores.csv',float_precision='round_trip')
    keys=['category','defect_type','image']
    assert not a.duplicated(keys).any() and (a.seed==42).all() and len(a)==515
    mf=pd.read_csv(root/'data/dataset_manifest.csv')
    ref=pd.read_csv(root/'data/reference_manifest_all.csv')
    assert len(ref)==60
    for (seed,cat),x in ref.groupby(['seed','category']):
        seed2=int(seed)+10000*list(CATS).index(cat)
        train=mf[(mf.category==cat)&(mf.split=='train')].sort_values('image_path')
        assert (x.effective_seed==seed2).all()
        assert sorted(random.Random(seed2).sample(train.image_path.tolist(),4))==sorted(x.source_path)
        # The reference list hashes PNG bytes. Dataset duplicate checks use decoded pixels.
        assert x.sha256.nunique()==4 and (x.split=='train').all() and (x.label==0).all()
    print('Sampling records verified:',len(ref))
    print('Distinct filenames, distinct category/filename pairs:',a.image.nunique(),len(a.drop_duplicates(['category','image'])))
    rows=[]
    for cat in CATS:
        df,w,l,t,d,y=load(cat)
        x=a[a.category==cat].reset_index(drop=True)
        assert x[keys].equals(df[keys])
        for br,arr in [('lbp',l),('direction',t)]:
            z=h[(h.category==cat)&(h.branch==br)].reset_index(drop=True)
            assert x[keys].equals(z[keys]) and z.rebuild_match_false.all()
            zeros=(arr==0).all((1,2))
            assert np.array_equal(zeros,z.rebuild_match_true)
            print(cat,br,'both settings pass, all zero:',zeros.sum())
        for i in x.index[x.label==1]:
            r=x.loc[i]
            g=base.winclip_candidate_gate(w[i])[0]
            f=np.clip(w[i]+.1*d[i]*g*(1-w[i]),0,1)
            m=y[i].astype(bool)
            inc=f-w[i]
            assert np.all(inc>=0) and np.all(inc[g==0]==0) and m.sum()==r.defect_pixels
            ap0,ap1=[average_precision_score(m.ravel(),v.ravel()) for v in (w[i],f)]
            np.testing.assert_allclose([ap0,ap1],[r.ap_WinCLIP,r.ap_Guided_Combined],rtol=0,atol=1e-7)
            def first100(v):
                # Include the full boundary tie group.
                chosen=v>=np.partition(v.ravel(),-100)[-100]
                return int((chosen&m).sum()),int(chosen.sum())
            rows.append([cat,r.defect_type,r.image,int(m.sum()),int(((g>0)&m).sum()),
                         int(((inc>0)&m).sum()),int(((inc>0)&~m).sum()),*first100(w[i]),*first100(f),
                         ap0,ap1,ap1-ap0])
    b=pd.DataFrame(rows,columns=keys+'defect_pixels gated_defect increased_defect increased_background top_gt_before top_n_before top_gt_after top_n_after ap_before ap_after delta'.split())
    assert len(b)==382
    groups=b.groupby(['category','defect_type']).delta
    summary=groups.agg(n='size',improved=lambda x:sum(x>0),equal=lambda x:sum(x==0),declined=lambda x:sum(x<0),mean='mean',median='median',minimum='min',maximum='max').reset_index()
    assert len(summary)==25 and summary.n.sum()==382
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    b.to_csv(out/'image_audit.csv',index=False)
    summary.to_csv(out/'defect_types.csv',index=False)
    print('Verified',len(b),'images in',len(summary),'groups')
if __name__=='__main__':
    main()
