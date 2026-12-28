"""Check records, sampling, maps and original image scores. Offline; no torch needed."""
import hashlib,io,random
import numpy as np
import pandas as pd
from replay import ROOT, METRICS, CATS, load, base
from sklearn.metrics import roc_auc_score,average_precision_score

def check():
    if not __debug__: raise RuntimeError("Run without -O, as verification uses assertions")
    if (ROOT/'SHA256SUMS').exists():
        for row in (ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines():
            digest,key=row.split('  ',1)
            assert hashlib.sha256((ROOT/key).read_bytes()).hexdigest()==digest,key
    data=ROOT/'data'; rec=ROOT/'records'
    mf=pd.read_csv(data/'dataset_manifest.csv')
    assert len(mf)==1781==mf.sha256.nunique()==mf.image_path.nunique()
    assert len(mf.query("split=='train' and label==0"))==1266
    refs=pd.read_csv(data/'reference_manifest_seed_42.csv')
    score=pd.read_csv(rec/'scores.csv')
    detail=pd.read_csv(rec/'heatmap_integrity_detail.csv')
    assert len(detail)==1030 and detail.rebuild_match_false.all()
    key=['category','defect_type','image']
    assert not score.duplicated(key).any() and len(score)==515
    summary=pd.read_csv(rec/'by_category.csv')
    assert len(summary)==70 and not summary.duplicated(['category','variant']).any()
    expected=pd.read_csv(rec/'macro.csv',index_col=0)
    np.testing.assert_allclose(summary.groupby('variant')[METRICS].mean().loc[expected.index],expected,atol=1e-12)
    orig=pd.read_csv(rec/'winclip_4shot_metrics.csv').set_index('category')
    for i,cat in enumerate(CATS):
        train=sorted(mf.query("category==@cat and split=='train'").image_path)
        sample=sorted(random.Random(42+i*10000).sample(train,4))
        assert sample==sorted(refs[refs.category==cat].source_path)
        df,w,l,t,d,y=load(cat)
        assert set(mf.query("category==@cat and split=='test'").image_path)==set(df.image_path)
        np.testing.assert_allclose([roc_auc_score(df.label,df.anomaly_score),average_precision_score(df.label,df.anomaly_score),base.f1_max(df.label,df.anomaly_score)],orig.loc[cat,['image_AUROC','image_AP','image_F1max']].astype(float),atol=1e-10)
        x=score[score.category==cat].reset_index(drop=True)
        assert df[key].equals(x[key])
        assert df.label.equals(x.label)
        assert np.allclose(df.anomaly_score,x.anomaly_score)
        h=detail[detail.category==cat].set_index(['defect_type','image','branch'])
        for j,row in enumerate(df.itertuples()):
            for branch,map_ in [('lbp',l[j]),('direction',t[j])]:
                buf=io.BytesIO()
                np.save(buf,map_,allow_pickle=False)
                assert hashlib.sha256(buf.getvalue()).hexdigest()==h.loc[(row.defect_type,row.image,branch),'sha256_map']
            r,_,_,fallback=base.winclip_candidate_gate(w[j])
            f=w[j]+.1*d[j]*r*(1-w[j])
            assert fallback==x.fallback[j]
            assert abs(base.top_fraction_mean(f)-x.Guided_Combined[j])<1e-6
        print(cat,len(x),'PASS')
    print('PASS 1781 images / 20 references / 515 test keys / 1030 branch maps / 70 metric rows')
if __name__=='__main__':check()
