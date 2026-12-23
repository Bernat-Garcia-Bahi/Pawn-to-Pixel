from comparar_validacio import *
import sys
def executar():
    res=Font(sys.argv[1])
    data=Font(sys.argv[2])
    preds=json.loads(res.read('prediccions_test.json'))
    images={i['id']:i for i in json.loads(data.read('_annotations.coco.json'))['images'] if Path(i['file_name']).name[:4] in ('G000','G022','G042')}
    assert len(preds)==len(images)==306 and set(images)=={p['image_id'] for p in preds}
    rows=[]
    for n,p in enumerate(preds,1):
        i=p['image_id']
        meta=images[i]
        name=Path(meta['file_name']).name
        foto=Image.open(io.BytesIO(data.read(name))).convert('RGB')
        assert foto.size==(meta['width'],meta['height'])
        boxes=np.float32(p['raw_boxes']).reshape(-1,4)
        scores=np.asarray(p['raw_scores'],float)
        b=puntuar(p['quad'],foto,boxes,scores)
        assert np.allclose(boxes[b['mask']],np.float32(p['boxes']).reshape(-1,4))
        r=localizar_tablero(foto,dict(amplada=512,regularitat=True))
        assert r is not None
        reg=puntuar(r['quad'],foto,boxes,scores)
        choice=dict(alternatives(b,reg))['cobertura']
        sel=reg if choice=='regularitat_512' else b
        q=r['quad'].tolist() if choice=='regularitat_512' else p['quad']
        rows.append(dict(image_id=i,grup=name[:4],metode=choice,quad=q,indices=np.flatnonzero(sel['mask']).tolist(),base=np.flatnonzero(b['mask']).tolist(),conflictes=sel['conflicts'],ocupades=sel['occupied']))
        if n%25==0:print(n,flush=True)
    Path('geometria.json').write_text(json.dumps(rows,default=int))
if __name__=='__main__':executar()
