"""Contrast pooling within one image, across defective images, and across all images."""
import pandas as pd
import numpy as np
from replay import load,base,CATS,ROOT
from sklearn.metrics import average_precision_score
import argparse
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=str,default='subset_ap.csv')
    path=p.parse_args().out
    rows=[]
    for cat in CATS:
        df,w,l,t,d,y=load(cat)
        r=np.stack([base.winclip_candidate_gate(m)[0] for m in w])
        pos=df.label.to_numpy()==1
        f=np.clip(w+.1*d*r*(1-w),0,1)
        for method,a in [('WinCLIP',w),('Guided_Combined',f)]:
            rows.append([cat,method,average_precision_score(y[pos].ravel(),a[pos].ravel()),np.mean([average_precision_score(b.ravel(),x.ravel()) for b,x in zip(y[pos],a[pos])])])
    out=pd.DataFrame(rows,columns=['category','variant','pooled_abnormal','mean_individual'])
    print(out.to_string(index=False))
    out.to_csv(path,index=False,mode='x')
if __name__=='__main__':main()
