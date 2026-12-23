"""Comparació de contorns amb les deteccions desades. Python 3.11+.
Ús: python comparar_validacio.py --resultats resultats_escacs.zip --dades "New Dataset.v2i.coco.zip"
Dependències: numpy scipy opencv-python Pillow. També admet carpetes descomprimides.
Només processa imatges dels grups de validació. No entrena ni carrega models.
"""
import argparse, csv, io, itertools, json
from pathlib import Path
from collections import defaultdict, Counter
from zipfile import ZipFile
import numpy as np
from PIL import Image
import cv2
from scipy.optimize import linear_sum_assignment

SEMILLA = 42
DESTINO_H = np.float32([[0,0],[512,0],[512,512],[0,512]])

def ordenar_esquinas(puntos):
    puntos = np.asarray(puntos,dtype=np.float32).reshape(4,2)
    centro = puntos.mean(axis=0)
    angulos = np.arctan2(puntos[:,1]-centro[1], puntos[:,0]-centro[0])
    orden = puntos[np.argsort(angulos)]
    orden = np.roll(orden,-np.argmin(orden.sum(axis=1)),axis=0)
    # Orden en coordenadas de imagen: superior izquierda, derecha, inferior derecha, izquierda.
    v1,v2 = orden[1]-orden[0], orden[2]-orden[1]
    if v1[0]*v2[1]-v1[1]*v2[0] < 0:
        orden = orden[[0,3,2,1]]
    return orden

def interseccion(l1,l2):
    punto = np.cross(l1,l2)
    if abs(punto[2]) < 1e-6:
        return None
    return punto[:2]/punto[2]

def calidad_cuadricula(gris):
    # Alternancia de las medianas de casillas, evitando sus bordes.
    valores = np.median(gris.reshape(8,16,8,16)[:,4:12,:,4:12], axis=(1,3))
    patron = (-1.)**np.indices((8,8)).sum(axis=0)
    centrados = valores-valores.mean()
    alternancia = abs(np.mean(centrados*patron))/(np.std(valores)+1e-6)
    gx = np.abs(cv2.Sobel(gris,cv2.CV_32F,1,0,ksize=3)).mean(axis=0)
    gy = np.abs(cv2.Sobel(gris,cv2.CV_32F,0,1,ksize=3)).mean(axis=1)
    esperadas = np.arange(16,128,16)
    lineas = []
    for perfil in [gx,gy]:
        picos = [np.max(perfil[p-2:p+3]) for p in esperadas]
        lineas.append(np.mean(picos)/(np.mean(perfil)+1e-6))
    return float(alternancia + 0.3*np.clip(np.mean(lineas)-1,0,4))

def localizar_tablero(foto,config):
    original = np.asarray(foto)
    w = config['amplada']
    h = max(1,round(foto.height*w/foto.width))
    reducida = cv2.resize(original,(w,h),interpolation=cv2.INTER_AREA)
    gris = cv2.cvtColor(reducida,cv2.COLOR_RGB2GRAY)
    suavizada = cv2.GaussianBlur(gris,(5,5),1.2)
    bordes = cv2.Canny(suavizada,50,150)
    segmentos = cv2.HoughLinesP(bordes,1,np.pi/180,threshold=50,
                                minLineLength=max(25,min(w,h)//7),maxLineGap=20)
    candidatos = []
    contornos,_ = cv2.findContours(bordes,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for contorno in sorted(contornos,key=cv2.contourArea,reverse=True)[:80]:
        perimetro = cv2.arcLength(contorno,True)
        aprox = cv2.approxPolyDP(contorno,0.025*perimetro,True)
        if len(aprox) == 4 and cv2.isContourConvex(aprox):
            candidatos.append(ordenar_esquinas(aprox))
    if segmentos is not None and len(segmentos) >= 4:
        seg = segmentos.reshape(-1,4).astype(float)
        vectores = seg[:,2:]-seg[:,:2]
        longitudes = np.linalg.norm(vectores,axis=1)
        angulos = np.arctan2(vectores[:,1],vectores[:,0])
        orientaciones = np.column_stack([np.cos(2*angulos),np.sin(2*angulos)]).astype(np.float32)
        cv2.setRNGSeed(SEMILLA)
        _,etiquetas,centros = cv2.kmeans(orientaciones,2,None,
            (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER,30,0.01),5,cv2.KMEANS_PP_CENTERS)
        familias = []
        centro_imagen = np.array([w/2,h/2])
        for k in range(2):
            seleccion = np.flatnonzero(etiquetas.ravel() == k)
            if not len(seleccion):
                familias.append([])
                continue
            angulo_medio = 0.5*np.arctan2(centros[k,1],centros[k,0])
            normal = np.array([-np.sin(angulo_medio),np.cos(angulo_medio)])
            lineas = []
            for j in seleccion[np.argsort(-longitudes[seleccion])]:
                p1,p2 = seg[j,:2],seg[j,2:]
                linea = np.cross(np.r_[p1,1.],np.r_[p2,1.])
                linea /= np.linalg.norm(linea[:2])
                denominador = np.dot(linea[:2],normal)
                if abs(denominador) < 0.5:
                    continue
                distancia = -(np.dot(linea[:2],centro_imagen)+linea[2])/denominador
                if any(abs(distancia-anterior[0]) < 8 for anterior in lineas):
                    continue
                lineas.append((distancia,linea,float(longitudes[j])))
                if len(lineas) == 12:
                    break
            pares = [(a,b) for a,b in itertools.combinations(lineas,2)
                     if abs(a[0]-b[0]) > min(w,h)*0.22]
            pares.sort(key=lambda par:par[0][2]+par[1][2],reverse=True)
            familias.append(pares[:18])
        for par_a,par_b in itertools.product(*familias):
            a1,a2 = par_a[0][1],par_a[1][1]
            b1,b2 = par_b[0][1],par_b[1][1]
            puntos = [interseccion(a1,b1),interseccion(a1,b2),
                      interseccion(a2,b2),interseccion(a2,b1)]
            if all(p is not None for p in puntos):
                candidatos.append(ordenar_esquinas(puntos))
    mejor = None
    distancia_borde = cv2.distanceTransform(255-bordes,cv2.DIST_L2,3)
    for puntos in candidatos:
        if not np.isfinite(puntos).all():
            continue
        area = abs(cv2.contourArea(puntos))
        if area < w*h*0.08 or area > w*h*0.98 or not cv2.isContourConvex(puntos):
            continue
        if (puntos[:,0] < 0).any() or (puntos[:,0] >= w).any() or (puntos[:,1] < 0).any() or (puntos[:,1] >= h).any():
            continue
        lados = np.linalg.norm(puntos-np.roll(puntos,-1,axis=0),axis=1)
        if min(lados) < min(w,h)*0.12 or max(lados)/min(lados) > 6:
            continue
        H128 = cv2.getPerspectiveTransform(puntos,np.float32([[0,0],[128,0],[128,128],[0,128]]))
        rect = cv2.warpPerspective(gris,H128,(128,128))
        # Distancia media de los cuatro lados a los bordes detectados.
        muestras = np.concatenate([a[None,:]*(1-np.linspace(0,1,30)[:,None])+
                                  b[None,:]*np.linspace(0,1,30)[:,None]
                                  for a,b in zip(puntos,np.roll(puntos,-1,axis=0))])
        mx = np.clip(np.round(muestras[:,0]).astype(int),0,w-1)
        my = np.clip(np.round(muestras[:,1]).astype(int),0,h-1)
        apoyo = np.exp(-distancia_borde[my,mx]/3).mean()
        base = 0.3*np.sqrt(area/(w*h)) + 0.5*apoyo + 0.2*min(float(rect.std())/45,1)
        margenes = [0,.025,.05,.075] if config['regularitat'] else [0]
        for margen in margenes:
            lo,hi = round(128*margen),round(128*(1-margen))
            interior = cv2.resize(rect[lo:hi,lo:hi],(128,128))
            puntuacion = base
            if config['regularitat']:
                puntuacion += calidad_cuadricula(interior)
            if mejor is None or puntuacion > mejor['score']:
                cuadrado = np.float32([[lo,lo],[hi,lo],[hi,hi],[lo,hi]])
                esquina_reducida = cv2.perspectiveTransform(cuadrado[None],np.linalg.inv(H128))[0]
                esquina_original = esquina_reducida*np.array([foto.width/w,foto.height/h],np.float32)
                H = cv2.getPerspectiveTransform(esquina_original.astype(np.float32),DESTINO_H)
                mejor = {'quad':esquina_original,'H':H,'score':float(puntuacion),
                         'escala':[w/foto.width,h/foto.height], 'marge':margen}
    return mejor

def matriz_iou(a,b):
    a,b = np.asarray(a).reshape(-1,4),np.asarray(b).reshape(-1,4)
    izq = np.maximum(a[:,None,:2],b[None,:,:2])
    der = np.minimum(a[:,None,2:],b[None,:,2:])
    inter = np.maximum(der-izq,0).prod(axis=2)
    area_a = np.maximum(a[:,2:]-a[:,:2],0).prod(axis=1)
    area_b = np.maximum(b[:,2:]-b[:,:2],0).prod(axis=1)
    return inter/np.maximum(area_a[:,None]+area_b[None,:]-inter,1e-9)

def emparejar(pred,real,clase_pred=None,clase_real=None):
    if len(pred) == 0 or len(real) == 0:
        return []
    iou = matriz_iou(pred,real)
    validas = iou >= .5
    if clase_pred is not None:
        validas &= np.asarray(clase_pred)[:,None] == np.asarray(clase_real)[None,:]
    # El premio de una pareja supera cualquier diferencia posible de suma de IoU.
    bonus = min(len(pred),len(real))+1
    puntuacion = validas*(bonus+iou)
    filas,columnas = linear_sum_assignment(-puntuacion)
    return [(int(i),int(j)) for i,j in zip(filas,columnas) if validas[i,j]]

def metricas_conteos(tp,fp,fn):
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/(tp+fn) if tp+fn else 0.
    return {'tp':int(tp),'fp':int(fp),'fn':int(fn),'precision':precision,'recall':recall,
            'f1':2*precision*recall/(precision+recall) if precision+recall else 0.}

def puntos_apoyo(cajas,fraccion):
    cajas = np.asarray(cajas).reshape(-1,4)
    return np.column_stack([(cajas[:,0]+cajas[:,2])/2,
                            cajas[:,1]+fraccion*(cajas[:,3]-cajas[:,1])]).astype(np.float32)


class Font:
    def __init__(self, path):
        p = Path(path)
        self.z = ZipFile(p) if p.is_file() else None
        self.files = defaultdict(list)
        for f in (self.z.namelist() if self.z else p.rglob('*')):
            self.files[Path(f).name].append(f)

    def read(self, name):
        opts = self.files[name]
        if len(opts) != 1:
            raise ValueError(f'Cal una sola còpia de {name}, trobades {len(opts)}')
        return self.z.read(opts[0]) if self.z else opts[0].read_bytes()

def puntuar(quad, foto, boxes, scores):
    # Mateix criteri i normalització per a tots dos candidats.
    if quad is None:
        return dict(mask=np.ones(len(boxes),bool), quality=-1., coverage=0.,
                    unique=0., score=-1., conflicts=0, occupied=0)
    q = np.float32(quad)
    H = cv2.getPerspectiveTransform(q, DESTINO_H)
    gray = cv2.cvtColor(np.asarray(foto),cv2.COLOR_RGB2GRAY)
    rect = cv2.warpPerspective(gray,H,(512,512))
    quality = calidad_cuadricula(cv2.resize(rect,(128,128),interpolation=cv2.INTER_AREA))/2.2
    pts = puntos_apoyo(boxes,.85)
    mask = np.array([cv2.pointPolygonTest(q,tuple(map(float,p)),False)>=0 for p in pts],bool)
    idx = np.flatnonzero(mask)
    cells = {}
    if len(idx):
        uv = cv2.perspectiveTransform(pts[idx][None],H)[0]
        for j,(u,v) in zip(idx,uv):
            if 0<=u<512 and 0<=v<512:
                key = (int(u//64),int(v//64))
                cells[key] = max(cells.get(key,0),scores[j])
    total = max(float(scores.sum()),1e-8)
    coverage = float(scores[mask].sum())/total
    unique = float(sum(cells.values()))/total
    # Pesos fixats abans de consultar les etiquetes. Empat a favor de Base.
    score = .4*quality + .3*coverage + .3*unique
    return dict(mask=mask,quality=quality,coverage=coverage,unique=unique,
                score=score,conflicts=int(len(idx)-len(cells)),occupied=len(cells))

def alternatives(b,r):
    def triar(key):
        return 'regularitat_512' if key(r)>key(b) else 'base_512'
    return [('ponderat',triar(lambda o:o['score'])),
            ('caselles',triar(lambda o:(o['occupied'],o['quality']))),
            ('cobertura',triar(lambda o:(int(o['mask'].sum()),o['occupied'],o['quality'])))]

def write_csv(path, rows):
    with open(path,'w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resultats',default='resultats_escacs.zip')
    parser.add_argument('--dades',default='New Dataset.v2i.coco.zip')
    parser.add_argument('--sortida',type=Path,default=Path('comparacio_validacio'))
    args=parser.parse_args()
    res, data = Font(args.resultats), Font(args.dades)
    preds=json.loads(res.read('prediccions_validacio.json'))
    assert json.loads(res.read('configuracio_tauler.json'))['nom']=='base_512'
    assert len(preds)==len({p['image_id'] for p in preds})==309
    coco=json.loads(data.read('_annotations.coco.json'))
    images={i['id']:i for i in coco['images'] if Path(i['file_name']).name[:4] in ('G019','G041','G083')}
    assert set(images)=={p['image_id'] for p in preds}, 'Cal el COCO original amb els mateixos IDs'
    gt=defaultdict(list)
    for ann in coco['annotations']:
        if ann['image_id'] in images:
            x,y,w,h=ann['bbox']
            gt[ann['image_id']].append([x,y,x+w,y+h])
    assert sum(map(len,gt.values()))==6252
    votes={(int(r['image_id']),r['config']):r['valoracio'] for r in
           csv.DictReader(io.StringIO(res.read('valoracio_validacio.csv').decode('utf-8-sig')))}
    rows=[]
    for n,p in enumerate(preds,1):
        i=p['image_id']
        meta=images[i]
        name=Path(meta['file_name']).name
        foto=Image.open(io.BytesIO(data.read(name))).convert('RGB')
        assert foto.size==(meta['width'],meta['height'])
        boxes=np.float32(p['raw_boxes']).reshape(-1,4)
        scores=np.asarray(p['raw_scores'],float)
        assert len(boxes)==len(scores)
        base=puntuar(p['quad'],foto,boxes,scores)
        expected=np.float32(p['boxes']).reshape(-1,4)
        actual=boxes[base['mask']]
        assert actual.shape==expected.shape and np.allclose(actual,expected), f'Filtre Base diferent a {i}'
        r=localizar_tablero(foto,dict(amplada=512,regularitat=True))
        regular=puntuar(r['quad'] if r else None,foto,boxes,scores)
        source='regularitat_512' if regular['score']>base['score'] else 'base_512'
        choices={'base_512':base,'regularitat_512':regular}
        for method,chosen in [('sense_filtre',None),('base_512','base_512'),('regularitat_512','regularitat_512'),]+alternatives(base,regular):
            obj=choices[chosen] if chosen else {}
            selected=boxes[obj['mask']] if chosen else boxes
            tp=len(emparejar(selected,np.float32(gt[i])))
            rows.append(dict(image_id=i,grup=name[:4],metode=method,candidat=chosen,
                tp=tp,fp=len(selected)-tp,fn=len(gt[i])-tp,visual=votes.get((i,chosen),''),
                **{k:v for k,v in obj.items() if k!='mask'}))
        if n%10==0: print(n,'/ 309',flush=True)
    args.sortida.mkdir(exist_ok=True,parents=True)
    rows.sort(key=lambda r:r['metode'])
    write_csv(args.sortida/'per_imatge.csv',rows)
    summary=[]
    for method in ('sense_filtre','base_512','regularitat_512','ponderat','caselles','cobertura'):
        subset=[r for r in rows if r['metode']==method]
        counts=[sum(r[k] for r in subset) for k in ('tp','fp','fn')]
        vis=Counter(r['visual'] for r in subset)
        row=dict(metode=method,**metricas_conteos(*counts),
                 conflictes=sum(r.get('conflicts',0) for r in subset) if method!='sense_filtre' else '',
                 regularitat=sum(r['candidat']=='regularitat_512' for r in subset),
                 **{k:vis[k] for k in ('correcte','parcial','incorrecte')})
        summary.append(row)
        print(row)
    write_csv(args.sortida/'resum.csv',summary)
    for alt in summary[3:]: print(alt['metode'], 'diferència F1 vs. Base (punts):',round(100*(alt['f1']-summary[1]['f1']),4))
    print('F1 de detecció amb IoU >= 0,5. Les valoracions visuals només cobreixen la mostra revisada.')

if __name__=='__main__':
    main()
