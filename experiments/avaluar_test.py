from comparar_validacio import *
import sys
res,data=Font(sys.argv[1]),Font(sys.argv[2])
preds={p['image_id']:p for p in json.loads(res.read('prediccions_test.json'))}
cls=json.loads(Path('classes.json').read_text())
geo=json.loads(Path('geometria.json').read_text())
gt=defaultdict(list); labels=defaultdict(list)
for a in json.loads(data.read('_annotations.coco.json'))['annotations']:
    i=a['image_id']
    if i not in preds:continue
    x,y,w,h=a['bbox'];gt[i].append([x,y,x+w,y+h]);labels[i].append(a['category_id']-1)
assert len(gt)==len(geo)==306 and sum(map(len,gt.values()))==6258
rows=[];grids={}
codes='AN RN CN PN DN TN AB RB CB PB DB TB'.split()
for g in geo:
    i=g['image_id'];p=preds[i]
    for k in ('base','cobertura'):
        ix=np.array(g['base' if k=='base' else 'indices'],int)
        boxes=np.float32(p['raw_boxes'])[ix];pred=np.array(cls[str(i)])[ix]
        real=np.float32(gt[i]);lab=np.array(labels[i])
        match=emparejar(boxes,real)
        c=len(emparejar(boxes,real,pred,lab))
        correct=sum(pred[a]==lab[b] for a,b in match)
        conflicts=len(p['conflicts']) if k=='base' else g['conflictes']
        occ=len(p['assignments']) if k=='base' else g['ocupades']
        rows.append(dict(id=i,grup=g['grup'],variant=k,metode=g['metode'] if k!='base' else 'base_512',gt=len(real),dins=len(ix),tp=len(match),tp_classe=c,encerts_cnn=correct,conflictes=conflicts,ocupades=occ))
        if k=='cobertura':
            H=cv2.getPerspectiveTransform(np.float32(g['quad']),DESTINO_H)
            grid=[['·']*8 for _ in range(8)]
            if len(ix):
                points=cv2.perspectiveTransform(puntos_apoyo(boxes,.85)[None],H)[0]
                for j in np.argsort(-np.array(p['raw_scores'])[ix]):
                    u,v=points[j]
                    if 0<=u<512 and 0<=v<512:
                        a,b=int(v//64),int(u//64)
                        if grid[a][b]=='·':grid[a][b]=codes[pred[j]]
            assert sum(v!='·' for row in grid for v in row)==occ
            grids[i]=grid
out=[]
for group in ['total','G000','G022','G042']:
 for k in ('base','cobertura'):
    s=[r for r in rows if r['variant']==k and (group=='total' or r['grup']==group)]
    def total(key):return sum(r[key] for r in s)
    for criterion in ['tp','tp_classe']:
        t=total(criterion)
        out.append(dict(grup=group,variant=k,criteri=criterion,fotos=len(s),**metricas_conteos(t,total('dins')-t,total('gt')-t),exactitud_cnn=total('encerts_cnn')/total('tp'),conflictes=total('conflictes'),ocupades=total('ocupades'),regularitat=sum(r['metode']=='regularitat_512' for r in s)))
assert [out[j]['tp'] for j in (0,1)]==[5908,5735] and out[0]['conflictes']==457
write_csv(Path('resum_test.csv'),out);write_csv(Path('per_foto_test.csv'),rows)
Path('graelles_test.json').write_text(json.dumps(grids,ensure_ascii=False))
print(Path('resum_test.csv').read_text())
