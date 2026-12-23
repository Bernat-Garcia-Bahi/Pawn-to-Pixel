"""Inferència de la CNN ponderada a partir dels pesos numèrics de Keras."""
from comparar_validacio import *
from PIL import ImageOps
import sys,h5py
def cnn(x,weights):
    x=np.float32(x)/np.float32(255)
    for w,b in weights[:2]:
        blocks=np.lib.stride_tricks.sliding_window_view(x,(3,3),axis=(1,2))
        n,h,l=blocks.shape[:3]
        a=blocks.transpose(0,1,2,4,5,3).reshape(n*h*l,-1)
        y=(a@w.reshape(-1,len(b))+b).reshape(n,h,l,-1)
        h,l=h//2,l//2
        x=np.maximum(y[:,:2*h,:2*l].reshape(n,h,2,l,2,-1).max(axis=(2,4)),0)
    x=x.reshape(len(x),-1)
    for w,b in weights[2:3]: x=np.maximum(x@w+b,0)
    w,b=weights[-1]
    y=x@w+b
    y=np.exp(y-y.max(axis=1,keepdims=True))
    return y/y.sum(axis=1,keepdims=True)
def crop(foto,box):
    a,b,c,d=box
    r=foto.crop((max(0,int(np.floor(a))),max(0,int(np.floor(b))),min(foto.width,int(np.ceil(c))),min(foto.height,int(np.ceil(d)))))
    return np.asarray(ImageOps.pad(r,(96,96),method=Image.Resampling.BICUBIC,color='gray'))
if __name__=='__main__':
    res,data=Font(sys.argv[1]),Font(sys.argv[2])
    wfile=ZipFile(io.BytesIO(res.read('cnn_seleccionada.keras')))
    with h5py.File(io.BytesIO(wfile.read('model.weights.h5'))) as f:
        weights=[[f[f'layers/{k}/vars/{j}'][()] for j in (0,1)] for k in ['conv2d','conv2d_1','dense','dense_1']]
    preds=json.loads(res.read('prediccions_test.json'))
    images={i['id']:i for i in json.loads(data.read('_annotations.coco.json'))['images'] if Path(i['file_name']).name[:4] in ('G000','G022','G042')}
    out={};diff=0;total=0
    for n,p in enumerate(preds,1):
        i=p['image_id']
        foto=Image.open(io.BytesIO(data.read(Path(images[i]['file_name']).name))).convert('RGB')
        boxes=np.float32(p['raw_boxes']).reshape(-1,4)
        prob=cnn([crop(foto,x) for x in boxes],weights)
        chosen=[p['raw_boxes'].index(box) for box in p['boxes']]
        diff+=int(np.sum(prob.argmax(axis=1)[chosen]!=np.array(p['class_labels'])))
        total+=len(chosen)
        out[i]=prob.argmax(axis=1).tolist()
        if n%50==0:print(n,total,diff,flush=True)
    print(total,diff)
    assert total==5913 and diff==0
    Path('classes.json').write_text(json.dumps(out))
