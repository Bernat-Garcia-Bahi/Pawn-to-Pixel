"""Executar a la carpeta que conté per_imatge.csv i resum.csv."""
import pandas as pd
from pathlib import Path
df=pd.read_csv('per_imatge.csv')
summary=pd.read_csv('resum.csv').set_index('metode')
base=df[df.metode=='base_512'].set_index('image_id')
ids=base.index[base.visual.notna()]
assert len(ids)==20 and len(df)==309*6 and not df.duplicated(['metode','image_id']).any()
assert (summary.loc['base_512',['tp','fp','fn','conflictes']].to_numpy()==[5910,1,342,447]).all()
assert (summary.loc['sense_filtre',['tp','fp','fn']].to_numpy()==[6248,2,4]).all()
assert (df.quality.dropna()>=0).all(), 'Hi ha imatges sense cap candidat'
rows=[]
for nom,sub in [('total',df),('inicials',df[df.image_id.isin(ids)]),('restants',df[~df.image_id.isin(ids)]),*df.groupby('grup')]:
 for method in summary.index:
    s=sub[sub.metode==method].set_index('image_id')
    a,b,c=map(int,s[['tp','fp','fn']].sum())
    delta=s.tp-base.loc[s.index,'tp']
    rows.append(dict(mostra=nom,metode=method,fotos=len(s),tp=a,fp=b,fn=c,precisio=a/(a+b),sensibilitat=a/(a+c),f1=2*a/(2*a+b+c),conflictes=s.conflicts.sum(min_count=1),ocupades=s.occupied.sum(min_count=1),mes_vp=int((delta>0).sum()),iguals=int((delta==0).sum()),menys_vp=int((delta<0).sum()),regularitat=int((s.candidat=='regularitat_512').sum())))
out=pd.DataFrame(rows)
out.to_csv('per_grup.csv',index=False)
print(out[out.metode.isin(['base_512','regularitat_512','cobertura','caselles'])].to_string(index=False))
for k in ['cobertura','caselles']:
 sel=df[df.metode==k].set_index('image_id')
 print(k,(sel.tp-base.tp).nlargest(4),(sel.tp-base.tp).nsmallest(4))
