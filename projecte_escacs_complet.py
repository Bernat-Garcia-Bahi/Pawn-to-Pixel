#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Proyecto completo de análisis de un tablero de ajedrez · PIV.

Python 3.11 recomendado. Instala las dependencias con
    python -m pip install -r requirements.txt

Coloca el ZIP junto a este script y ejecuta
    python projecte_escacs_complet.py

También puedes indicar rutas desde la consola
    python projecte_escacs_complet.py --zip "New Dataset.v2i.coco.zip"
    python projecte_escacs_complet.py --salida "trabajo_escacs" --foto "tablero.jpg"

El programa prepara los datos, compara dos CNN, localiza el tablero, entrena
un detector y genera una representación de 8 × 8. Pide valoraciones visuales
por consola y confirmación antes del test. Cierra las ventanas de las figuras
para continuar. Con --sin-ventanas se guardan las figuras para revisión externa.
Los resultados quedan en trabajo_escacs/resultats y resultats_escacs.zip.

Se conservan los grupos del cuaderno original, las 12 clases y los recortes
96 × 96. La primera CNN se entrena desde cero y la variante pondera clases.
YOLOv8n parte de pesos COCO de Ultralytics. Las métricas se calculan al ejecutar.
La localización del tablero utiliza heurísticas que requieren revisión visual.

La sintaxis y las funciones principales se han comprobado con datos sintéticos.
El entrenamiento y la calidad sobre el dataset requieren ejecutar este programa.

Datos, versión 2 y licencia CC BY 4.0 según el guion
https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2
Keras https://keras.io/api/
OpenCV https://docs.opencv.org/4.x/
Ultralytics https://docs.ultralytics.com/models/yolov8/
"""

import argparse
import sys
from pathlib import Path


def leer_opciones(argv=None):
    carpeta = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--zip', default=str(carpeta / 'New Dataset.v2i.coco.zip'),
                        help='Ruta al dataset COCO original.')
    parser.add_argument('--salida', default=str(carpeta / 'trabajo_escacs'),
                        help='Carpeta para datos preparados, modelos y resultados.')
    parser.add_argument('--foto', help='Foto propia opcional para probar el sistema al terminar.')
    parser.add_argument('--sin-ventanas', action='store_true',
                        help='Guardar figuras sin abrir ventanas. Revisa los PNG antes de valorarlos.')
    return parser.parse_args(argv)


def main(argv=None):
    opciones = leer_opciones(argv)
    ruta_zip = Path(opciones.zip).expanduser().resolve()
    if not ruta_zip.is_file():
        raise SystemExit(f'No se encuentra el ZIP: {ruta_zip}. Indica su ruta con --zip.')
    if opciones.foto and not Path(opciones.foto).expanduser().is_file():
        raise SystemExit(f'No se encuentra la foto: {opciones.foto}')
    if opciones.sin_ventanas:
        import matplotlib
        matplotlib.use('Agg')

    # BLOQUE 01 · Importaciones, semilla y carpetas de trabajo
    print('\n--- Bloque 01 · Importaciones, semilla y carpetas de trabajo ---')


    import os, json, re, random, hashlib, shutil, time, itertools, platform
    from pathlib import PurePosixPath
    from zipfile import ZipFile, is_zipfile
    from collections import Counter, defaultdict
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import cv2
    import imagehash
    from PIL import Image, ImageOps, ImageDraw
    from tqdm import tqdm
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
    from sklearn.neighbors import NearestNeighbors
    from scipy.optimize import linear_sum_assignment
    import tensorflow as tf
    from tensorflow.keras import layers

    SEMILLA = 42
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)
    tf.keras.utils.set_random_seed(SEMILLA)
    try:
        tf.config.experimental.enable_op_determinism()
    except AttributeError:
        pass
    # TensorFlow deja memoria disponible para el detector de PyTorch.
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)

    RAIZ = Path(opciones.salida).expanduser().resolve()
    RESULTADOS = RAIZ / 'resultats'
    ORIGINALES = RAIZ / 'originals'
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    ORIGINALES.mkdir(parents=True, exist_ok=True)

    def guardar_json(nombre, contenido):
        destino = RESULTADOS / nombre
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(json.dumps(contenido, indent=2, ensure_ascii=False), encoding='utf-8')

    def guardar_figura(nombre):
        plt.savefig(RESULTADOS / nombre, dpi=140, bbox_inches='tight')
        if not opciones.sin_ventanas:
            plt.show()
        plt.close()

    print('TensorFlow:', tf.__version__)
    print('GPU:', tf.config.list_physical_devices('GPU'))

    def mostrar_tabla(tabla):
        print(tabla.to_string())
        print()



    # BLOQUE 02 · Leer el ZIP y conservar los originales
    print('\n--- Bloque 02 · Leer el ZIP y conservar los originales ---')

    RUTA_ZIP = ruta_zip
    assert RUTA_ZIP.exists(), 'Comprueba el ZIP indicado con --zip.'
    assert is_zipfile(RUTA_ZIP), 'El ZIP está incompleto o dañado. Descarga una copia válida.'

    with ZipFile(RUTA_ZIP) as z:
        error_zip = z.testzip()
        assert error_zip is None, f'Archivo dañado dentro del ZIP: {error_zip}'
        candidatos = []
        for nombre in z.namelist():
            if nombre.lower().endswith('.json'):
                contenido = json.loads(z.read(nombre))
                if isinstance(contenido, dict) and {'images', 'annotations', 'categories'} <= contenido.keys():
                    candidatos.append((nombre, contenido))
        assert len(candidatos) == 1, 'Se esperaba un solo JSON COCO. Revisa la exportación de la versión 2.'
        ruta_json, datos = candidatos[0]
        miembros = set(z.namelist())
        por_nombre = defaultdict(list)
        for nombre in miembros:
            por_nombre[PurePosixPath(nombre).name].append(nombre)
        rutas = {}
        for imagen in tqdm(datos['images'], desc='Copiando originales'):
            nombre = PurePosixPath(imagen['file_name']).name
            assert nombre not in rutas, f'Nombre repetido: {nombre}'
            candidata = str(PurePosixPath(ruta_json).parent / imagen['file_name'])
            if candidata not in miembros:
                assert len(por_nombre[nombre]) == 1, f'Ruta ambigua o ausente: {nombre}'
                candidata = por_nombre[nombre][0]
            destino = ORIGINALES / nombre
            contenido = z.read(candidata)
            if not destino.exists() or destino.read_bytes() != contenido:
                destino.write_bytes(contenido)
            rutas[nombre] = destino

    imagenes = {i['id']: i for i in datos['images']}
    assert len(imagenes) == len(datos['images']), 'IDs de imagen repetidos.'
    nombres = {c['id']: c['name'] for c in datos['categories']}
    recuento = Counter(p['category_id'] for p in datos['annotations'])
    ids_activos = sorted(k for k, n in recuento.items() if n > 0)
    assert len(ids_activos) == 12 and recuento[0] == 0, 'Revisa las categorías de esta exportación.'
    id_a_clase = {id_coco: j for j, id_coco in enumerate(ids_activos)}
    clases = [nombres[k] for k in ids_activos]
    piezas_por_imagen = defaultdict(list)
    for pieza in datos['annotations']:
        assert pieza['image_id'] in imagenes and pieza['category_id'] in id_a_clase
        piezas_por_imagen[pieza['image_id']].append(pieza)

    print('Imágenes:', len(imagenes), '| Piezas:', sum(recuento.values()))
    assert len(imagenes) == 2077 and sum(recuento.values()) == 43142, 'Los totales difieren del guion.'
    guardar_json('etiquetes.json', {
        'coco_a_cnn': id_a_clase, 'classes_cnn': clases, 'detector': {'0': 'peça'},
        'preprocessament': {'size': [96, 96], 'mode': 'RGB', 'padding': 'gray',
                           'resize': 'PIL ImageOps.pad BICUBIC', 'pixels': '0..255',
                           'normalitzacio': 'Rescaling(1/255) dentro de la CNN'}
    })


    # BLOQUE 03 · Particiones por grupos y comprobación de coordenadas
    print('\n--- Bloque 03 · Particiones por grupos y comprobación de coordenadas ---')

    GRUPOS = {
        'entrenamiento': ['G006','G028','G033','G038','G047','G056','G058','G061','G072','G076','G078','G087','G091','G099'],
        'validacion': ['G019','G041','G083'],
        'test': ['G000','G022','G042']
    }
    assert [len(v) for v in GRUPOS.values()] == [14,3,3]
    lista = list(itertools.chain.from_iterable(GRUPOS.values()))
    assert len(set(lista)) == 20
    particion_por_grupo = {g: s for s, grupos in GRUPOS.items() for g in grupos}
    filas = []
    for imagen in tqdm(imagenes.values(), desc='Verificando fotos y cajas'):
        nombre = PurePosixPath(imagen['file_name']).name
        match = re.match(r'G[0-9]{3}', nombre)
        assert match and match.group() in particion_por_grupo, nombre
        grupo = match.group()
        with Image.open(rutas[nombre]) as foto:
            ancho, alto = foto.size
        assert (ancho, alto) == (imagen['width'], imagen['height']), f'Dimensión incoherente: {nombre}'
        for p in piezas_por_imagen[imagen['id']]:
            x,y,w,h = p['bbox']
            assert np.isfinite([x,y,w,h]).all() and w > 0 and h > 0, p
            assert x >= -1 and y >= -1 and x+w <= ancho+1 and y+h <= alto+1, p
        filas.append({'image_id': imagen['id'], 'imatge': nombre, 'grup': grupo,
                      'particio': particion_por_grupo[grupo], 'width': ancho, 'height': alto,
                      'peces': len(piezas_por_imagen[imagen['id']])})
    manifest = pd.DataFrame(filas)
    manifest.to_csv(RESULTADOS / 'particions_escacs.csv', index=False)
    particion_por_imagen = dict(zip(manifest.image_id, manifest.particio))
    ids_por_particion = {s: manifest.loc[manifest.particio == s, 'image_id'].tolist() for s in GRUPOS}
    recuentos = {s: Counter() for s in GRUPOS}
    for p in datos['annotations']:
        recuentos[particion_por_imagen[p['image_id']]][nombres[p['category_id']]] += 1
    tabla = pd.DataFrame(recuentos).reindex(clases).fillna(0).astype(int)
    assert (tabla > 0).all().all(), 'Falta alguna clase en una partición.'
    resumen = manifest.groupby('particio').agg(imatges=('image_id','size'), peces=('peces','sum'))
    resumen['grups'] = pd.Series({s: ', '.join(g) for s,g in GRUPOS.items()})
    mostrar_tabla(resumen)
    mostrar_tabla(tabla)
    resumen.to_csv(RESULTADOS / 'resum_particions.csv')
    tabla.to_csv(RESULTADOS / 'classes_particions.csv')

    # Verificación visual de cajas originales y reescaladas.
    def abrir_foto(id_imagen):
        return Image.open(rutas[PurePosixPath(imagenes[id_imagen]['file_name']).name]).convert('RGB')

    def cajas_xyxy(id_imagen):
        cajas = []
        for p in piezas_por_imagen[id_imagen]:
            x,y,w,h = p['bbox']
            cajas.append([x,y,x+w,y+h])
        return np.asarray(cajas, dtype=np.float32).reshape(-1,4)

    def clases_reales(id_imagen):
        return np.array([id_a_clase[p['category_id']] for p in piezas_por_imagen[id_imagen]], dtype=int)

    fig, ejes = plt.subplots(3, 2, figsize=(14, 14))
    for fila, id_imagen in enumerate(random.Random(SEMILLA).sample(ids_por_particion['entrenamiento'], 3)):
        foto = abrir_foto(id_imagen)
        for columna, ancho_destino in enumerate([foto.width, 640]):
            alto_destino = round(foto.height * ancho_destino / foto.width)
            copia = foto.resize((ancho_destino, alto_destino))
            sx,sy = ancho_destino/foto.width, alto_destino/foto.height
            dibujo = ImageDraw.Draw(copia)
            for p in piezas_por_imagen[id_imagen]:
                x,y,w,h = p['bbox']
                caja = [sx*x,sy*y,sx*(x+w),sy*(y+h)]
                dibujo.rectangle(caja, outline='red', width=2)
                dibujo.text((caja[0],caja[1]), nombres[p['category_id']], fill='yellow')
            ejes[fila,columna].imshow(copia)
            ejes[fila,columna].set_title(f'{ancho_destino} × {alto_destino}; sx={sx:.3f}, sy={sy:.3f}')
            ejes[fila,columna].axis('off')
    plt.tight_layout()
    guardar_figura('verificacio_coordenades.png')


    # BLOQUE 04 · Duplicados y exploración del dataset
    print('\n--- Bloque 04 · Duplicados y exploración del dataset ---')

    huellas_archivo, huellas_pixel, hashes = {}, {}, []
    exactos = []
    for fila in tqdm(manifest.itertuples(), total=len(manifest), desc='Comprobando duplicados'):
        ruta = rutas[fila.imatge]
        foto = abrir_foto(fila.image_id)
        for nombre, huella, diccionario in [
            ('archivo', hashlib.sha256(ruta.read_bytes()).hexdigest(), huellas_archivo),
            ('pixeles', hashlib.sha256(str(foto.size).encode()+foto.tobytes()).hexdigest(), huellas_pixel)
        ]:
            if huella in diccionario:
                anterior = diccionario[huella]
                if anterior[1] != fila.particio:
                    exactos.append((nombre, anterior[0], fila.imatge))
            else:
                diccionario[huella] = (fila.imatge, fila.particio)
        hashes.append(np.asarray(imagehash.phash(foto).hash).ravel())
    assert not exactos, f'Hay duplicados entre particiones: {exactos[:5]}'

    vecinos = NearestNeighbors(metric='hamming', algorithm='brute', radius=2/64+1e-8).fit(hashes)
    distancias, indices = vecinos.radius_neighbors(hashes)
    candidatos = []
    for i, (ds, js) in enumerate(zip(distancias, indices)):
        for d,j in zip(ds,js):
            if j > i and manifest.iloc[i].particio != manifest.iloc[j].particio:
                candidatos.append({'id_a': int(manifest.iloc[i].image_id),
                                   'id_b': int(manifest.iloc[j].image_id),
                                   'distancia_hash': round(float(d)*64), 'duplicat_real': ''})
    candidatos_dup = pd.DataFrame(candidatos, columns=['id_a','id_b','distancia_hash','duplicat_real'])
    candidatos_dup.to_csv(RESULTADOS / 'possibles_duplicats.csv', index=False)
    print('Duplicados exactos:', len(exactos), '| Pares para revisar:', len(candidatos_dup))

    # Se crea una lámina por cada 12 pares para poder revisar todos.
    for inicio in range(0, len(candidatos_dup), 12):
        pagina = candidatos_dup.iloc[inicio:inicio+12]
        fig, ejes = plt.subplots(len(pagina), 2, figsize=(9, 2.5*len(pagina)), squeeze=False)
        for ejes_fila, par in zip(ejes, pagina.itertuples()):
            for eje, id_imagen in zip(ejes_fila, [par.id_a,par.id_b]):
                foto = abrir_foto(id_imagen)
                foto.thumbnail((480,360))
                eje.imshow(foto)
                eje.set_title(f'ID {id_imagen} · {particion_por_imagen[id_imagen]}')
                eje.axis('off')
        plt.tight_layout()
        guardar_figura(f'duplicats_{inicio//12:03d}.png')

    # Exploración de clases, tamaños relativos y piezas por foto.
    medidas = []
    for p in datos['annotations']:
        im = imagenes[p['image_id']]
        _,_,w,h = p['bbox']
        medidas.append([w,h,w/im['width'],h/im['height'],w*h/(im['width']*im['height'])])
    medidas = pd.DataFrame(medidas, columns=['width_px','height_px','width_rel','height_rel','area_rel'])
    medidas.describe().to_csv(RESULTADOS / 'mides_peces.csv')
    fig, ejes = plt.subplots(1,3,figsize=(18,5))
    tabla.sum(axis=1).sort_values().plot.barh(ax=ejes[0], title='Distribució de classes')
    ejes[1].hist(medidas.area_rel, bins=40)
    ejes[1].set(xlabel='Àrea peça / àrea foto', ylabel='Nombre de peces')
    manifest.peces.value_counts().sort_index().plot.bar(ax=ejes[2], title='Peces per foto')
    plt.tight_layout()
    guardar_figura('exploracio_dades.png')
    mostrar_tabla(medidas.median())


    # BLOQUE 05 · Fijar las muestras de valoración visual
    # Revisa las láminas de posibles duplicados antes de confirmar por consola.
    print('\n--- Bloque 05 · Fijar las muestras de valoración visual ---')

    def muestra_visual(particion):
        seleccion = []
        for numero, grupo in enumerate(sorted(GRUPOS[particion])):
            candidatas = manifest[manifest.grup == grupo].sort_values(['peces','imatge'])
            n = [7,7,6][numero]
            posiciones = np.linspace(0,len(candidatas)-1,n).round().astype(int)
            seleccion.extend(candidatas.iloc[posiciones].image_id.tolist())
        assert len(set(seleccion)) == 20
        return seleccion

    muestra_val = muestra_visual('validacion')
    muestra_test = muestra_visual('test')
    guardar_json('mostres_visuals.json', {'validacio': muestra_val, 'test': muestra_test})
    print('Muestra de validación fijada:', muestra_val)

    if len(candidatos_dup):
        respuesta = input('Revisa las láminas de duplicados. Escribe REVISADOS si todos los candidatos son fotos distintas: ')
        assert respuesta.strip() == 'REVISADOS', 'Revisa y corrige el reparto antes de entrenar.'
    guardar_json('auditoria_duplicats.json', {'exactes':0, 'parelles_revisades':len(candidatos_dup),
                                            'criteri':'SHA256 archivo y píxeles; pHash distancia <= 2; revisión visual'})


    # BLOQUE 06 · Extraer los recortes de 96 × 96
    print('\n--- Bloque 06 · Extraer los recortes de 96 × 96 ---')

    RECORTES = RAIZ / 'retalls_96'

    def preparar_recorte(foto, caja_xyxy):
        x1,y1,x2,y2 = caja_xyxy
        x1,y1 = max(0,int(np.floor(x1))), max(0,int(np.floor(y1)))
        x2,y2 = min(foto.width,int(np.ceil(x2))), min(foto.height,int(np.ceil(y2)))
        if x2 <= x1 or y2 <= y1:
            raise ValueError('Caja vacía después de limitarla a la imagen.')
        recorte = foto.crop((x1,y1,x2,y2))
        return ImageOps.pad(recorte, (96,96), method=Image.Resampling.BICUBIC, color='gray')

    catalogo = []
    for id_imagen, imagen in tqdm(imagenes.items(), desc='Recortando'):
        foto = abrir_foto(id_imagen)
        particion = particion_por_imagen[id_imagen]
        for p, caja in zip(piezas_por_imagen[id_imagen], cajas_xyxy(id_imagen)):
            clase = id_a_clase[p['category_id']]
            ruta = RECORTES / particion / clases[clase] / f'{p["id"]}.png'
            ruta.parent.mkdir(parents=True,exist_ok=True)
            if not ruta.exists():
                preparar_recorte(foto,caja).save(ruta)
            catalogo.append({'ruta': str(ruta), 'image_id':id_imagen, 'annotation_id':p['id'],
                             'particio':particion, 'clase':clase})
    catalogo = pd.DataFrame(catalogo).sort_values('annotation_id').reset_index(drop=True)
    catalogo.to_csv(RESULTADOS / 'cataleg_retalls.csv', index=False)
    print(catalogo.groupby('particio').size())

    fig,ejes = plt.subplots(2,6,figsize=(13,5))
    for clase,eje in enumerate(ejes.flat):
        fila = catalogo[(catalogo.particio == 'entrenamiento') & (catalogo.clase == clase)].iloc[0]
        eje.imshow(Image.open(fila.ruta))
        eje.set_title(clases[clase])
        eje.axis('off')
    plt.tight_layout()
    guardar_figura('exemples_12_classes.png')


    # BLOQUE 07 · Cargar los lotes de la CNN
    print('\n--- Bloque 07 · Cargar los lotes de la CNN ---')

    LOTE = 32

    def cargar_dataset(particion, entrenar=False):
        filas = catalogo[catalogo.particio == particion]
        ds = tf.data.Dataset.from_tensor_slices((filas.ruta.to_numpy(), filas.clase.to_numpy(dtype=np.int32)))
        if entrenar:
            ds = ds.shuffle(len(filas), seed=SEMILLA, reshuffle_each_iteration=True)
        def leer(ruta, etiqueta):
            imagen = tf.io.decode_png(tf.io.read_file(ruta), channels=3)
            imagen = tf.ensure_shape(imagen, [96,96,3])
            return tf.cast(imagen,tf.float32), etiqueta
        return ds.map(leer,num_parallel_calls=tf.data.AUTOTUNE).batch(LOTE).prefetch(tf.data.AUTOTUNE)

    validacion = cargar_dataset('validacion')
    y_val = catalogo.loc[catalogo.particio == 'validacion','clase'].to_numpy()
    print('Recortes de validación:',len(y_val))


    # BLOQUE 08 · Entrenar y comparar dos CNN desde cero
    # Se reutilizan los checkpoints y sus historiales si la etapa ya está completa.
    # Para repetir un experimento con otra configuración, usa otra carpeta --salida.
    print('\n--- Bloque 08 · Entrenar y comparar dos CNN desde cero ---')

    EPOCAS_CNN = 10

    def crear_cnn():
        tf.keras.utils.set_random_seed(SEMILLA)
        return tf.keras.Sequential([
            layers.Input((96,96,3)), layers.Rescaling(1./255),
            layers.Conv2D(16,3,activation='relu'), layers.MaxPooling2D(),
            layers.Conv2D(32,3,activation='relu'), layers.MaxPooling2D(),
            layers.Flatten(), layers.Dense(32,activation='relu'), layers.Dense(12,activation='softmax')
        ])

    conteos_train = catalogo[catalogo.particio == 'entrenamiento'].clase.value_counts()
    pesos_clase = {int(k): float(conteos_train.sum()/(12*v)) for k,v in conteos_train.items()}
    guardar_json('configuracio_cnn.json', {'epochs':EPOCAS_CNN, 'batch':LOTE,'seed':SEMILLA,
        'optimizer':'Adam 0.001', 'loss':'sparse_categorical_crossentropy', 'input':[96,96,3],
        'pesos_classes_variant':pesos_clase, 'inicialitzacio':'aleatoria desde cero'})
    comparacion_cnn = []
    for nombre, pesos in [('base',None),('ponderada',pesos_clase)]:
        ruta_modelo = RESULTADOS / f'cnn_{nombre}.keras'
        ruta_historia = RESULTADOS / f'historial_{nombre}.csv'
        ruta_tiempo = RESULTADOS / f'temps_{nombre}.json'
        if not ruta_modelo.exists() or not ruta_historia.exists() or not ruta_tiempo.exists():
            tf.keras.backend.clear_session()
            modelo = crear_cnn()
            modelo.compile(optimizer=tf.keras.optimizers.Adam(0.001),
                           loss='sparse_categorical_crossentropy',metrics=['accuracy'])
            modelo.summary()
            inicio = time.perf_counter()
            historia = modelo.fit(cargar_dataset('entrenamiento', True), validation_data=validacion,
                epochs=EPOCAS_CNN, class_weight=pesos,
                callbacks=[tf.keras.callbacks.ModelCheckpoint(str(ruta_modelo),monitor='val_loss',save_best_only=True),
                           tf.keras.callbacks.CSVLogger(str(ruta_historia))])
            guardar_json(ruta_tiempo.name, {'segons':time.perf_counter()-inicio})
        modelo = tf.keras.models.load_model(ruta_modelo)
        prob = modelo.predict(validacion,verbose=0)
        pred = prob.argmax(axis=1)
        np.save(RESULTADOS / f'prob_val_{nombre}.npy',prob)
        tiempo = json.loads(ruta_tiempo.read_text())['segons']
        comparacion_cnn.append({'model':nombre, 'accuracy':accuracy_score(y_val,pred),
            'macro_f1':f1_score(y_val,pred,labels=range(12),average='macro',zero_division=0),
            'segons_entrenament':tiempo})
        h = pd.read_csv(ruta_historia)
        fig,ejes = plt.subplots(1,2,figsize=(11,4))
        ejes[0].plot(h.epoch+1,h.loss,label='train')
        ejes[0].plot(h.epoch+1,h.val_loss,label='validació')
        ejes[0].set(title=f'Pèrdua · {nombre}',xlabel='Època')
        ejes[1].plot(h.epoch+1,h.accuracy,label='train')
        ejes[1].plot(h.epoch+1,h.val_accuracy,label='validació')
        ejes[1].set(title=f'Accuracy · {nombre}',xlabel='Època')
        for eje in ejes: eje.legend()
        guardar_figura(f'corbes_{nombre}.png')
    comparacion_cnn = pd.DataFrame(comparacion_cnn).sort_values('macro_f1',ascending=False)
    comparacion_cnn.to_csv(RESULTADOS / 'comparacio_cnn_validacio.csv',index=False)
    mostrar_tabla(comparacion_cnn)
    nombre_cnn = comparacion_cnn.iloc[0]['model']
    shutil.copy2(RESULTADOS / f'cnn_{nombre_cnn}.keras', RESULTADOS / 'cnn_seleccionada.keras')
    clasificador = tf.keras.models.load_model(RESULTADOS / 'cnn_seleccionada.keras')
    print('Seleccionada por macro-F1 de validación:',nombre_cnn)


    # BLOQUE 09 · Confusiones y sensibilidad a la resolución
    print('\n--- Bloque 09 · Confusiones y sensibilidad a la resolución ---')

    tipos = np.array([c.split('-',1)[1] for c in clases])
    colores = np.array([c.split('-',1)[0] for c in clases])

    def metricas_clasificacion(real,pred):
        if len(real) == 0:
            return {'n':0,'accuracy':None,'macro_f1':None,'error_tipus':None,'error_color':None}
        return {'n':int(len(real)), 'accuracy':float(accuracy_score(real,pred)),
            'macro_f1':float(f1_score(real,pred,labels=range(12),average='macro',zero_division=0)),
            'error_tipus':float(np.mean(tipos[real] != tipos[pred])),
            'error_color':float(np.mean(colores[real] != colores[pred]))}

    def mostrar_confusion(real,pred,nombre):
        matriz = confusion_matrix(real,pred,labels=range(12))
        pd.DataFrame(matriz,index=clases,columns=clases).to_csv(RESULTADOS / f'{nombre}.csv')
        fig,eje = plt.subplots(figsize=(11,9))
        ConfusionMatrixDisplay(matriz,display_labels=clases).plot(ax=eje,xticks_rotation=90,colorbar=False)
        plt.tight_layout()
        guardar_figura(f'{nombre}.png')

    prob = np.load(RESULTADOS / f'prob_val_{nombre_cnn}.npy')
    pred = prob.argmax(axis=1)
    guardar_json('classificacio_validacio.json',metricas_clasificacion(y_val,pred))
    mostrar_confusion(y_val,pred,'confusio_validacio')
    fallos = np.flatnonzero(y_val != pred)[:12]
    if len(fallos):
        filas_val = catalogo[catalogo.particio == 'validacion'].reset_index(drop=True)
        fig,ejes = plt.subplots(3,4,figsize=(14,10))
        for eje in ejes.flat: eje.axis('off')
        for eje,j in zip(ejes.flat,fallos):
            eje.imshow(Image.open(filas_val.iloc[j].ruta))
            eje.set_title(f'Real {clases[y_val[j]]}\nPred {clases[pred[j]]}')
        plt.tight_layout()
        guardar_figura('errors_cnn_validacio.png')

    resoluciones = []
    for lado in [96,64]:
        ds = validacion
        if lado == 64:
            ds = ds.map(lambda x,y: (tf.image.resize(tf.image.resize(x,[64,64]),[96,96]),y))
        inicio = time.perf_counter()
        salida = clasificador.predict(ds,verbose=0).argmax(axis=1)
        resoluciones.append({'detall_px':lado,'segons':time.perf_counter()-inicio,
                             **metricas_clasificacion(y_val,salida)})
    mostrar_tabla(pd.DataFrame(resoluciones))
    pd.DataFrame(resoluciones).to_csv(RESULTADOS / 'sensibilitat_resolucio_validacio.csv',index=False)


    # BLOQUE 10 · Definir el localizador automático del tablero
    print('\n--- Bloque 10 · Definir el localizador automático del tablero ---')

    CONFIGS_TAULER = [
        {'nom':'base_512','amplada':512,'regularitat':False},
        {'nom':'regularitat_512','amplada':512,'regularitat':True},
        {'nom':'base_640','amplada':640,'regularitat':False},
        {'nom':'regularitat_640','amplada':640,'regularitat':True}
    ]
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
        valores = np.zeros((8,8),dtype=float)
        for r in range(8):
            for c in range(8):
                valores[r,c] = np.median(gris[r*16+4:r*16+12,c*16+4:c*16+12])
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
            seg = np.asarray(segmentos).reshape(-1,4).astype(float)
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

    def dibujar_cuadricula(rectificada):
        salida = rectificada.copy()
        for k in range(9):
            t = min(k*64,511)
            cv2.line(salida,(t,0),(t,511),(0,255,0),1)
            cv2.line(salida,(0,t),(511,t),(0,255,0),1)
        return salida

    cache_tableros = {}
    def tablero_id(id_imagen,config):
        clave = (id_imagen,config['nom'])
        if clave not in cache_tableros:
            cache_tableros[clave] = localizar_tablero(abrir_foto(id_imagen),config)
        return cache_tableros[clave]


    # BLOQUE 11 · Valorar las variantes sobre 20 fotos de validación
    # Cierra cada figura para continuar y escribe c, p o i en la consola.
    # Con --sin-ventanas, abre las láminas PNG en la carpeta resultats para valorarlas.
    print('\n--- Bloque 11 · Valorar las variantes sobre 20 fotos de validación ---')

    def valorar_muestra(ids_muestra,config,particion):
        print('Criterio visual: correcte exige las 64 casillas, exclusión del marco y cuadrícula alineada.')
        print('Usa parcial si el tablero se reconoce con marco, recortes leves o desalineación.')
        print('Usa incorrecte ante pérdida importante de casillas, mesa incluida o rectificación fallida.')
        carpeta = RESULTADOS / f'visual_{particion}_{config["nom"]}'
        carpeta.mkdir(exist_ok=True)
        ruta_valoracion = RESULTADOS / f'valoracio_{particion}.csv'
        columnas = ['image_id','config','valoracio','segons','score']
        valoraciones = pd.read_csv(ruta_valoracion) if ruta_valoracion.exists() else pd.DataFrame(columns=columnas)
        for id_imagen in ids_muestra:
            guardada = (valoraciones.image_id == id_imagen) & (valoraciones.config == config['nom'])
            if guardada.any() and valoraciones.loc[guardada,'valoracio'].iloc[0] in ['correcte','parcial','incorrecte']:
                continue
            inicio = time.perf_counter()
            res = tablero_id(id_imagen,config)
            segundos = time.perf_counter()-inicio
            foto = np.array(abrir_foto(id_imagen))
            fig,ejes = plt.subplots(1,2,figsize=(12,5))
            if res is not None:
                cv2.polylines(foto,[np.round(res['quad']).astype(np.int32)],True,(255,0,0),max(2,foto.shape[1]//400))
                rect = cv2.warpPerspective(np.array(abrir_foto(id_imagen)),res['H'],(512,512))
                ejes[1].imshow(dibujar_cuadricula(rect))
            else:
                ejes[1].text(.5,.5,'Sense candidat',ha='center')
            ejes[0].imshow(foto)
            ejes[0].set_title(f'ID {id_imagen} · {config["nom"]}')
            for eje in ejes: eje.axis('off')
            plt.tight_layout()
            plt.savefig(carpeta / f'{id_imagen}.png',dpi=120,bbox_inches='tight')
            print('Revisa la figura:', carpeta / f'{id_imagen}.png')
            if not opciones.sin_ventanas:
                plt.show()
            plt.close()
            estado = 'incorrecte' if res is None else ''
            while estado not in ['correcte','parcial','incorrecte']:
                respuesta = input('c = correcte, p = parcial, i = incorrecte: ').strip().lower()
                estado = {'c':'correcte','p':'parcial','i':'incorrecte'}.get(respuesta,respuesta)
            fila = {'image_id':id_imagen,'config':config['nom'],'valoracio':estado,
                    'segons':segundos,'score':None if res is None else res['score']}
            valoraciones = valoraciones.loc[~guardada]
            valoraciones = pd.concat([valoraciones,pd.DataFrame([fila])],ignore_index=True)
            valoraciones.to_csv(ruta_valoracion,index=False)
        return valoraciones

    for config in CONFIGS_TAULER:
        valoraciones_val = valorar_muestra(muestra_val,config,'validacio')
    resumen_visual = pd.crosstab(valoraciones_val.config,valoraciones_val.valoracio).reindex(
        columns=['correcte','parcial','incorrecte'],fill_value=0)
    resumen_visual['segons_mitjans'] = valoraciones_val.groupby('config').segons.mean()
    resumen_visual.to_csv(RESULTADOS / 'comparacio_localitzador.csv')
    mostrar_tabla(resumen_visual)
    # Selección reproducible a partir de la valoración humana. Desempate por tiempo.
    orden_visual = resumen_visual.sort_values(['correcte','parcial','segons_mitjans'],ascending=[False,False,True])
    nombre_config = orden_visual.index[0]
    config_tablero = next(c for c in CONFIGS_TAULER if c['nom'] == nombre_config)
    print('Variante seleccionada:',config_tablero)
    guardar_json('configuracio_tauler.json',config_tablero)


    # BLOQUE 12 · Histogramas, perfiles y Fourier
    print('\n--- Bloque 12 · Histogramas, perfiles y Fourier ---')

    ejemplos_analisis = [muestra_val[0],muestra_val[7],muestra_val[14]]
    for id_imagen in ejemplos_analisis:
        foto = np.array(abrir_foto(id_imagen))
        escala = min(1,640/foto.shape[1])
        pequena = cv2.resize(foto,(round(foto.shape[1]*escala),round(foto.shape[0]*escala)))
        res = tablero_id(id_imagen,config_tablero)
        if res is None:
            print('Sin rectificación para ID',id_imagen)
            continue
        rect = cv2.warpPerspective(foto,res['H'],(512,512))
        fig,ejes = plt.subplots(2,4,figsize=(18,8))
        for fila,(titulo,rgb) in enumerate([('Original',pequena),('Rectificat',rect)]):
            gris = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            bordes = cv2.Canny(gris,50,150)
            espectro = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(gris.astype(float)-gris.mean()))))
            ejes[fila,0].imshow(rgb)
            ejes[fila,0].set_title(titulo)
            ejes[fila,0].axis('off')
            for canal,color in enumerate(['r','g','b']):
                ejes[fila,1].hist(rgb[:,:,canal].ravel(),bins=64,color=color,alpha=.3,density=True)
            ejes[fila,1].set_title('Histogrames RGB')
            ejes[fila,2].plot(np.linspace(0,1,bordes.shape[1]),bordes.mean(axis=0),label='verticals')
            ejes[fila,2].plot(np.linspace(0,1,bordes.shape[0]),bordes.mean(axis=1),label='horitzontals')
            ejes[fila,2].set_title('Perfils de vores, posició relativa')
            ejes[fila,2].legend()
            ejes[fila,3].imshow(espectro,cmap='magma')
            ejes[fila,3].set_title('Magnitud de Fourier, log')
            ejes[fila,3].axis('off')
        plt.tight_layout()
        guardar_figura(f'analisi_fourier_{id_imagen}.png')


    # BLOQUE 13 · Preparar las etiquetas del detector genérico
    print('\n--- Bloque 13 · Preparar las etiquetas del detector genérico ---')

    import yaml
    import torch
    import ultralytics
    from ultralytics import YOLO

    DETECTOR_DATOS = RAIZ / 'detector_dades'
    for particion, ids in ids_por_particion.items():
        carpeta_imagen = DETECTOR_DATOS / 'images' / particion
        carpeta_label = DETECTOR_DATOS / 'labels' / particion
        carpeta_imagen.mkdir(parents=True,exist_ok=True)
        carpeta_label.mkdir(parents=True,exist_ok=True)
        for id_imagen in ids:
            im = imagenes[id_imagen]
            nombre = PurePosixPath(im['file_name']).name
            destino = carpeta_imagen / nombre
            if not destino.exists():
                try:
                    os.link(rutas[nombre], destino)
                except OSError:
                    shutil.copy2(rutas[nombre], destino)
            etiquetas = []
            for p in piezas_por_imagen[id_imagen]:
                x,y,w,h = p['bbox']
                x1,y1 = max(0,x),max(0,y)
                x2,y2 = min(im['width'],x+w),min(im['height'],y+h)
                etiquetas.append(f'0 {(x1+x2)/2/im["width"]:.8f} {(y1+y2)/2/im["height"]:.8f} '
                                  f'{(x2-x1)/im["width"]:.8f} {(y2-y1)/im["height"]:.8f}')
            (carpeta_label / f'{Path(nombre).stem}.txt').write_text('\n'.join(etiquetas))
    config_datos = {'path':str(DETECTOR_DATOS),'train':'images/entrenamiento',
                    'val':'images/validacion','test':'images/test','names':{0:'peça'}}
    ruta_yaml = RAIZ / 'peces.yaml'
    ruta_yaml.write_text(yaml.safe_dump(config_datos,allow_unicode=True))
    shutil.copy2(ruta_yaml,RESULTADOS / 'peces.yaml')
    print('GPU PyTorch:',torch.cuda.is_available())


    # BLOQUE 14 · Entrenar YOLOv8n
    # En Windows, TensorFlow estándar puede usar CPU aunque PyTorch disponga de GPU.
    # La aceleración se muestra al iniciar. El detector usa workers=0 para ejecución local.
    print('\n--- Bloque 14 · Entrenar YOLOv8n ---')

    del clasificador
    tf.keras.backend.clear_session()
    import gc
    gc.collect()

    RUTA_DETECTOR = RESULTADOS / 'detector_best.pt'
    CARPETA_ENTRENAMIENTO = RESULTADOS / 'yolo' / 'entrenament'
    RUTA_ULTIMO_CHECKPOINT = CARPETA_ENTRENAMIENTO / 'weights' / 'last.pt'
    RUTA_MEJOR_CHECKPOINT = CARPETA_ENTRENAMIENTO / 'weights' / 'best.pt'
    CONFIG_TRAIN_DETECTOR = dict(epochs=30,imgsz=640,batch=8,seed=SEMILLA,workers=0,
        optimizer='AdamW',lr0=0.001,patience=10,deterministic=True,
        degrees=5,translate=0.1,scale=0.3,fliplr=0.5,flipud=0.,
        mosaic=0.5,close_mosaic=5,hsv_h=0.015,hsv_s=0.4,hsv_v=0.3)

    def entrenar_detector_si_falta():
        if RUTA_DETECTOR.exists():
            return {'mode': 'model_ja_disponible', 'model': str(RUTA_DETECTOR)}

        # Los checkpoints finalizados tienen epoch=-1 y carecen de optimizador.
        # En ese caso se recupera el best.pt elegido durante el entrenamiento.
        checkpoint = None
        if RUTA_ULTIMO_CHECKPOINT.exists():
            checkpoint = RUTA_ULTIMO_CHECKPOINT
        elif RUTA_MEJOR_CHECKPOINT.exists():
            checkpoint = RUTA_MEJOR_CHECKPOINT

        reanudar = False
        if checkpoint is not None:
            detector_inicial = YOLO(str(checkpoint))
            estado = detector_inicial.ckpt or {}
            epoca = int(estado.get('epoch', -1))
            quedan_epocas = epoca + 1 < CONFIG_TRAIN_DETECTOR['epochs']
            reanudar = epoca >= 0 and quedan_epocas and estado.get('optimizer') is not None
            if not reanudar:
                if not RUTA_MEJOR_CHECKPOINT.exists():
                    raise FileNotFoundError(
                        'El entrenamiento está finalizado y falta weights/best.pt. '
                        'Recupera ese archivo para conservar el modelo seleccionado.'
                    )
                shutil.copy2(RUTA_MEJOR_CHECKPOINT, RUTA_DETECTOR)
                print('Modelo seleccionado recuperado desde:', RUTA_MEJOR_CHECKPOINT)
                return {'mode': 'best_recuperat', 'origen': str(RUTA_MEJOR_CHECKPOINT),
                        'model': str(RUTA_DETECTOR), 'epoch_checkpoint': epoca}
            print('Reanudando el entrenamiento desde:', checkpoint)
        else:
            detector_inicial = YOLO('yolov8n.pt')

        inicio = time.perf_counter()
        detector_inicial.train(data=str(ruta_yaml),project=str(RESULTADOS / 'yolo'),
            name='entrenament',exist_ok=True,device=0 if torch.cuda.is_available() else 'cpu',
            resume=reanudar,**CONFIG_TRAIN_DETECTOR)
        segundos = time.perf_counter() - inicio
        mejor = Path(detector_inicial.trainer.best)
        if not mejor.is_file():
            raise FileNotFoundError('El entrenamiento no ha generado weights/best.pt.')
        shutil.copy2(mejor, RUTA_DETECTOR)
        guardar_json('temps_detector.json', {
            'segons': segundos, 'abast': 'sessió actual', 'reanuda': reanudar
        })
        return {'mode': 'reanuda_entrenament' if reanudar else 'entrenament_des_de_coco',
                'checkpoint': None if checkpoint is None else str(checkpoint),
                'model': str(RUTA_DETECTOR), 'segons_sessio': segundos}

    estado_detector = entrenar_detector_si_falta()
    guardar_json('estat_detector.json', estado_detector)

    guardar_json('configuracio_detector_train.json',{
        **CONFIG_TRAIN_DETECTOR,'pesos_inicials':'Ultralytics yolov8n.pt, preentrenado en COCO',
        'font':'https://docs.ultralytics.com/models/yolov8/', 'classes':{'0':'peça'}})
    detector = YOLO(str(RUTA_DETECTOR))


    # BLOQUE 15 · Definir las métricas con correspondencia uno a uno
    print('\n--- Bloque 15 · Definir las métricas con correspondencia uno a uno ---')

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

    def evaluar_detector(predicciones,ids):
        tp=fp=fn=0
        for id_imagen in ids:
            cajas = predicciones[id_imagen]['boxes']
            reales = cajas_xyxy(id_imagen)
            n = len(emparejar(cajas,reales))
            tp += n
            fp += len(cajas)-n
            fn += len(reales)-n
        return metricas_conteos(tp,fp,fn)

    # Contratos del evaluador: duplicados y clases erróneas.
    assert len(emparejar([[0,0,10,10],[0,0,10,10]],[[0,0,10,10]])) == 1
    assert len(emparejar([[0,0,10,10]],[[0,0,10,10]],[0],[1])) == 0
    assert len(emparejar([],[[0,0,10,10]])) == 0
    print('Comprobaciones del evaluador superadas.')


    # BLOQUE 16 · Seleccionar resolución, confianza y NMS con validación
    print('\n--- Bloque 16 · Seleccionar resolución, confianza y NMS con validación ---')

    def predecir_detector(ids,imgsz,nms):
        salida = {}
        inicio = time.perf_counter()
        for id_imagen in tqdm(ids,desc=f'Detector {imgsz}, NMS {nms}'):
            # array RGB -> BGR para el lector de arrays de Ultralytics
            bgr = np.array(abrir_foto(id_imagen))[:,:,::-1].copy()
            resultado = detector.predict(bgr,imgsz=imgsz,conf=.05,iou=nms,max_det=100,
                                         verbose=False,device=0 if torch.cuda.is_available() else 'cpu')[0]
            cajas = resultado.boxes.xyxy.cpu().numpy().reshape(-1,4)
            scores = resultado.boxes.conf.cpu().numpy()
            assert tuple(resultado.orig_shape) == (bgr.shape[0],bgr.shape[1])
            salida[id_imagen] = {'boxes':cajas,'scores':scores}
        return salida,(time.perf_counter()-inicio)/max(len(ids),1)

    def filtrar_confianza(predicciones,conf):
        return {i:{'boxes':p['boxes'][p['scores'] >= conf],
                   'scores':p['scores'][p['scores'] >= conf]} for i,p in predicciones.items()}

    comparaciones_detector = []
    mejor_detector = None
    pred_val = None
    for imgsz in [512,640]:
        for nms in [.4,.6]:
            pred_brutas,segundos = predecir_detector(ids_por_particion['validacion'],imgsz,nms)
            for conf in [.15,.25,.4,.55]:
                pred_actual = filtrar_confianza(pred_brutas,conf)
                metricas = evaluar_detector(pred_actual,ids_por_particion['validacion'])
                fila = {'imgsz':imgsz,'nms_iou':nms,'conf':conf,'segons_foto':segundos,
                        'pixels_entrada_max':imgsz**2,**metricas}
                comparaciones_detector.append(fila)
                if mejor_detector is None or fila['f1'] > mejor_detector['f1']:
                    mejor_detector = fila
                    pred_val = pred_actual
    comparaciones_detector = pd.DataFrame(comparaciones_detector)
    comparaciones_detector.to_csv(RESULTADOS / 'comparacio_detector_validacio.csv',index=False)
    mostrar_tabla(comparaciones_detector.sort_values('f1',ascending=False))
    config_detector = {k:mejor_detector[k] for k in ['imgsz','nms_iou','conf']}
    guardar_json('configuracio_detector_inferencia.json',config_detector)
    print('Configuración seleccionada:',config_detector)


    # BLOQUE 17 · Integrar detector, filtrado, CNN y asignación a casillas
    # La confianza del detector y la probabilidad del clasificador se conservan por separado.
    print('\n--- Bloque 17 · Integrar detector, filtrado, CNN y asignación a casillas ---')

    clasificador = tf.keras.models.load_model(RESULTADOS / 'cnn_seleccionada.keras')

    def puntos_apoyo(cajas,fraccion):
        cajas = np.asarray(cajas).reshape(-1,4)
        return np.column_stack([(cajas[:,0]+cajas[:,2])/2,
                                cajas[:,1]+fraccion*(cajas[:,3]-cajas[:,1])]).astype(np.float32)

    def aplicar_filtro(pred,id_imagen,fraccion):
        res = tablero_id(id_imagen,config_tablero)
        puntos = puntos_apoyo(pred['boxes'],fraccion)
        if res is None:
            mascara = np.ones(len(puntos),dtype=bool)
        else:
            mascara = np.array([cv2.pointPolygonTest(res['quad'].astype(np.float32),tuple(map(float,p)),False) >= 0
                                for p in puntos],dtype=bool)
        return {'boxes':pred['boxes'][mascara], 'scores':pred['scores'][mascara],
                'points':puntos[mascara]},res

    # Se fija el localizador antes de comparar el punto de apoyo.
    comparacion_apoyo = []
    for fraccion in [.85,.90,.95]:
        filtradas = {i:aplicar_filtro(pred_val[i],i,fraccion)[0] for i in ids_por_particion['validacion']}
        comparacion_apoyo.append({'fraccion':fraccion,**evaluar_detector(filtradas,ids_por_particion['validacion'])})
    comparacion_apoyo = pd.DataFrame(comparacion_apoyo)
    comparacion_apoyo.to_csv(RESULTADOS / 'comparacio_suport_validacio.csv',index=False)
    mostrar_tabla(comparacion_apoyo)
    FRACCION_APOYO = float(comparacion_apoyo.sort_values('f1',ascending=False,kind='stable').iloc[0].fraccion)
    guardar_json('configuracio_integracio.json',{'fraccion_apoyo':FRACCION_APOYO,
        'frontera_ambigua_caselles':.08,'conflicte':'mayor confianza detector, desempate por orden',
        'fallada_tauler':'conservar detecciones, cuadrícula pendiente', 'rectificacio':[512,512]})

    abreviaturas_tipo = {'bishop':'A','king':'R','knight':'C','pawn':'P','queen':'D','rook':'T'}
    abreviaturas = [abreviaturas_tipo[t]+('B' if color == 'white' else 'N') for t,color in zip(tipos,colores)]

    def integrar(id_imagen,pred):
        conservadas,res = aplicar_filtro(pred,id_imagen,FRACCION_APOYO)
        cajas = conservadas['boxes']
        foto = abrir_foto(id_imagen)
        if len(cajas):
            entradas = np.stack([np.asarray(preparar_recorte(foto,c)) for c in cajas]).astype(np.float32)
            probabilidades = clasificador.predict(entradas,batch_size=32,verbose=0)
            etiquetas = probabilidades.argmax(axis=1)
            puntuaciones = probabilidades.max(axis=1)
        else:
            etiquetas,puntuaciones = np.array([],dtype=int),np.array([])
        matriz = np.full((8,8),'·',dtype=object)
        asignaciones,conflictos = [],[]
        if res is not None and len(cajas):
            uv = cv2.perspectiveTransform(conservadas['points'][None],res['H'])[0]
            ocupadas = {}
            for j in np.argsort(-conservadas['scores'],kind='stable'):
                u,v = uv[j]
                if not (0 <= u < 512 and 0 <= v < 512):
                    continue
                col,fila = int(u//64),int(v//64)
                fracciones = np.array([u/64,v/64]) % 1
                ambigua = bool(np.min(np.minimum(fracciones,1-fracciones)) < .08)
                asignacion = {'deteccio':int(j),'fila':fila,'columna':col,'ambigua':ambigua,
                              'classe':clases[etiquetas[j]]}
                if (fila,col) in ocupadas:
                    conflictos.append({**asignacion,'guanyadora':ocupadas[(fila,col)]})
                    continue
                ocupadas[(fila,col)] = int(j)
                matriz[fila,col] = abreviaturas[etiquetas[j]]
                asignaciones.append(asignacion)
        return {**conservadas,'labels':etiquetas,'class_scores':puntuaciones,'board':res,
                'grid':matriz,'assignments':asignaciones,'conflicts':conflictos}

    def evaluar_integracion(ids,predicciones,particion):
        integradas = {}
        tp=fp=fn=0
        reales_clase,pred_clase = [],[]
        for id_imagen in tqdm(ids,desc=f'Integración {particion}'):
            res = integrar(id_imagen,predicciones[id_imagen])
            integradas[id_imagen] = res
            reales = cajas_xyxy(id_imagen)
            etiquetas = clases_reales(id_imagen)
            parejas_geo = emparejar(res['boxes'],reales)
            for i,j in parejas_geo:
                reales_clase.append(etiquetas[j])
                pred_clase.append(res['labels'][i])
            parejas_completas = emparejar(res['boxes'],reales,res['labels'],etiquetas)
            n = len(parejas_completas)
            tp += n
            fp += len(res['boxes'])-n
            fn += len(reales)-n
        tabla_eval = pd.DataFrame([
            {'component':'detector_sense_filtre',**evaluar_detector(predicciones,ids)},
            {'component':'detector_amb_filtre',**evaluar_detector(integradas,ids)},
            {'component':'sistema_complet',**metricas_conteos(tp,fp,fn)}
        ])
        tabla_eval.to_csv(RESULTADOS / f'metriques_sistema_{particion}.csv',index=False)
        reales_clase,pred_clase = np.array(reales_clase,dtype=int),np.array(pred_clase,dtype=int)
        guardar_json(f'cnn_deteccions_{particion}.json',metricas_clasificacion(reales_clase,pred_clase))
        if len(reales_clase):
            mostrar_confusion(reales_clase,pred_clase,f'confusio_deteccions_{particion}')
        fallos_tablero = sum(r['board'] is None for r in integradas.values())
        guardar_json(f'incidencies_{particion}.json',{'fallades_tauler':fallos_tablero,
            'definicio_fallades_tauler':'nombre de fotos sin candidato; calidad geométrica valorada aparte',
            'conflictes':sum(len(r['conflicts']) for r in integradas.values()),
            'punts_ambigus':sum(a['ambigua'] for r in integradas.values() for a in r['assignments'])})
        mostrar_tabla(tabla_eval)
        return integradas

    integradas_val = evaluar_integracion(ids_por_particion['validacion'],pred_val,'validacio')


    # BLOQUE 18 · Guardar ejemplos y analizar errores
    print('\n--- Bloque 18 · Guardar ejemplos y analizar errores ---')

    def mostrar_resultado(id_imagen,res,particion):
        foto = np.array(abrir_foto(id_imagen))
        originales = foto.copy()
        reales = cajas_xyxy(id_imagen)
        parejas = emparejar(res['boxes'],reales)
        emparejadas = {i for i,j in parejas}
        anotadas = {j for i,j in parejas}
        grosor = max(2,foto.shape[1]//500)
        for j,caja in enumerate(res['boxes']):
            x1,y1,x2,y2 = np.round(caja).astype(int)
            color = (0,255,0) if j in emparejadas else (255,0,0)
            cv2.rectangle(foto,(x1,y1),(x2,y2),color,grosor)
            texto = f'{abreviaturas[res["labels"][j]]} d={res["scores"][j]:.2f} c={res["class_scores"][j]:.2f}'
            cv2.putText(foto,texto,(x1,max(15,y1)),cv2.FONT_HERSHEY_SIMPLEX,.6,color,grosor)
            cv2.circle(foto,tuple(np.round(res['points'][j]).astype(int)),grosor*2,(0,255,255),-1)
        for j,caja in enumerate(reales):
            if j not in anotadas:
                x1,y1,x2,y2 = np.round(caja).astype(int)
                cv2.rectangle(foto,(x1,y1),(x2,y2),(255,255,0),grosor)
        fig,ejes = plt.subplots(1,3,figsize=(18,6))
        ejes[0].imshow(foto)
        ejes[0].set_title(f'ID {id_imagen} · deteccions')
        if res['board'] is not None:
            rect = cv2.warpPerspective(originales,res['board']['H'],(512,512))
            ejes[1].imshow(dibujar_cuadricula(rect))
            ejes[1].set_title('Rectificació')
            ejes[2].imshow((np.indices((8,8)).sum(axis=0)%2),cmap='gray',vmin=-.3,vmax=1.3)
            for fila,col in itertools.product(range(8),repeat=2):
                if res['grid'][fila,col] != '·':
                    ejes[2].text(col,fila,res['grid'][fila,col],ha='center',va='center',color='red',fontsize=12,
                                 bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
            ejes[2].set_xticks(range(8))
            ejes[2].set_yticks(range(8))
            ejes[2].set_title('Caselles assignades')
            ejes[2].set_xlabel('Columna')
            ejes[2].set_ylabel('Fila')
        else:
            ejes[1].text(.5,.5,'Localització fallida',ha='center')
            ejes[2].text(.5,.5,'Graella pendent',ha='center')
        for eje in ejes[:2]: eje.axis('off')
        plt.tight_layout()
        guardar_figura(f'exemple_{particion}_{id_imagen}.png')
        print('Conflictos:',len(res['conflicts']),'| Apoyos ambiguos:',sum(a['ambigua'] for a in res['assignments']))

    def guardar_predicciones(integradas,brutas,particion):
        salida = []
        for id_imagen,res in integradas.items():
            salida.append({'image_id':int(id_imagen), 'raw_boxes':brutas[id_imagen]['boxes'].tolist(),
                'raw_scores':brutas[id_imagen]['scores'].tolist(),
                'boxes':res['boxes'].tolist(),'detector_scores':res['scores'].tolist(),
                'class_labels':res['labels'].tolist(),'classifier_scores':res['class_scores'].tolist(),
                'support_points':res['points'].tolist(),
                'quad':None if res['board'] is None else res['board']['quad'].tolist(),
                'homography':None if res['board'] is None else res['board']['H'].tolist(),
                'grid':None if res['board'] is None else res['grid'].tolist(),
                'assignments':res['assignments'],'conflicts':res['conflicts']})
        guardar_json(f'prediccions_{particion}.json',salida)

    def elegir_errores(ids,integradas):
        ranking = []
        for i in ids:
            res = integradas[i]
            parejas = emparejar(res['boxes'],cajas_xyxy(i))
            fallos = len(res['boxes'])+len(cajas_xyxy(i))-2*len(parejas)
            fallos += sum(res['labels'][p] != clases_reales(i)[r] for p,r in parejas)
            ranking.append((fallos,i))
        return [i for _,i in sorted(ranking,reverse=True)[:3]]

    guardar_predicciones(integradas_val,pred_val,'validacio')
    for i in list(dict.fromkeys([muestra_val[0]]+elegir_errores(ids_por_particion['validacion'],integradas_val))):
        mostrar_resultado(i,integradas_val[i],'validacio')


    # BLOQUE 19 · Congelar la configuración antes de evaluar test
    print('\n--- Bloque 19 · Congelar la configuración antes de evaluar test ---')

    config_final = {'seed':SEMILLA,'groups':GRUPOS,'cnn':nombre_cnn,
        'board':config_tablero,'detector':config_detector,'support':FRACCION_APOYO,
        'matching':'Hungarian maximum cardinality then IoU, IoU >= 0.5',
        'aggregation':'micro global TP/FP/FN',
        'versions':{'python':platform.python_version(),'tensorflow':tf.__version__,
                    'opencv':cv2.__version__,'ultralytics':ultralytics.__version__,'torch':torch.__version__}}
    guardar_json('configuracio_final.json',config_final)
    print(json.dumps(config_final,indent=2,ensure_ascii=False))
    print('Comprueba las figuras y las tablas de validación antes de continuar.')


    # BLOQUE 20 · Evaluación final y revisión visual de test
    # Escribe TEST solo cuando hayas terminado los ajustes con validación.
    # Pulsa Intro para omitir el test y guardar los resultados de validación.
    print('\n--- Bloque 20 · Evaluación final y revisión visual de test ---')

    confirmacion_test = input('Si has terminado los ajustes con validación, escribe TEST; Intro para omitir: ').strip()
    if confirmacion_test == 'TEST':

        y_test = catalogo.loc[catalogo.particio == 'test','clase'].to_numpy()
        prob_test = clasificador.predict(cargar_dataset('test'),verbose=0)
        pred_test_cnn = prob_test.argmax(axis=1)
        np.save(RESULTADOS / 'prob_test_cnn.npy',prob_test)
        guardar_json('classificacio_test.json',metricas_clasificacion(y_test,pred_test_cnn))
        mostrar_confusion(y_test,pred_test_cnn,'confusio_test')
        print('CNN sobre recortes anotados:',metricas_clasificacion(y_test,pred_test_cnn))

        pred_test_brutas,tiempo_test = predecir_detector(ids_por_particion['test'],
                                                      config_detector['imgsz'],config_detector['nms_iou'])
        pred_test = filtrar_confianza(pred_test_brutas,config_detector['conf'])
        integradas_test = evaluar_integracion(ids_por_particion['test'],pred_test,'test')
        guardar_predicciones(integradas_test,pred_test,'test')
        guardar_json('temps_inferencia_test.json',{'detector_segons_foto':tiempo_test})

        # Ejemplos de fallos de la CNN sobre recortes anotados de test.
        indices_error = np.flatnonzero(y_test != pred_test_cnn)[:12]
        if len(indices_error):
            filas_test = catalogo[catalogo.particio == 'test'].reset_index(drop=True)
            fig,ejes = plt.subplots(3,4,figsize=(14,10))
            for eje in ejes.flat: eje.axis('off')
            for eje,j in zip(ejes.flat,indices_error):
                eje.imshow(Image.open(filas_test.iloc[j].ruta))
                eje.set_title(f'Real {clases[y_test[j]]}\nPred {clases[pred_test_cnn[j]]}')
            plt.tight_layout()
            guardar_figura('errors_cnn_test.png')

        valoraciones_test = valorar_muestra(muestra_test,config_tablero,'test')
        resumen_test = pd.crosstab(valoraciones_test.config,valoraciones_test.valoracio).reindex(
            columns=['correcte','parcial','incorrecte'],fill_value=0)
        resumen_test.to_csv(RESULTADOS / 'valoracio_manual_tauler_test.csv')
        mostrar_tabla(resumen_test)
        for i in list(dict.fromkeys([muestra_test[0]]+elegir_errores(ids_por_particion['test'],integradas_test))):
            mostrar_resultado(i,integradas_test[i],'test')
    else:
        print('Evaluación de test pendiente. Se guardarán los resultados disponibles.')


    # BLOQUE 21 · Probar una foto propia opcional
    # Indica la foto con --foto ruta/a/la/imagen.jpg. El argumento es opcional.
    print('\n--- Bloque 21 · Probar una foto propia opcional ---')

    subidas = {}
    if opciones.foto:
        ruta_propia = Path(opciones.foto).expanduser().resolve()
        subidas[ruta_propia.name] = ruta_propia.read_bytes()
    for nombre,contenido in subidas.items():
        try:
            foto_nueva = Image.open(__import__('io').BytesIO(contenido)).convert('RGB')
        except Exception:
            print('No es una imagen legible:',nombre)
            continue
        nuevo_id = -1
        while nuevo_id in imagenes:
            nuevo_id -= 1
        ruta_nueva = ORIGINALES / f'propia_{abs(nuevo_id)}.png'
        foto_nueva.save(ruta_nueva)
        rutas[ruta_nueva.name] = ruta_nueva
        imagenes[nuevo_id] = {'id':nuevo_id,'file_name':ruta_nueva.name,
                             'width':foto_nueva.width,'height':foto_nueva.height}
        bgr = np.array(foto_nueva)[:,:,::-1].copy()
        deteccion = detector.predict(bgr,imgsz=config_detector['imgsz'],conf=config_detector['conf'],
            iou=config_detector['nms_iou'],max_det=100,verbose=False)[0]
        pred_nueva = {'boxes':deteccion.boxes.xyxy.cpu().numpy().reshape(-1,4),
                      'scores':deteccion.boxes.conf.cpu().numpy()}
        res_nuevo = integrar(nuevo_id,pred_nueva)
        # Aquí las cajas se muestran sin ground truth, pues la foto propia carece de anotaciones.
        fig,ejes = plt.subplots(1,2,figsize=(12,6))
        dibujo = foto_nueva.copy()
        trazos = ImageDraw.Draw(dibujo)
        for caja,etiqueta in zip(res_nuevo['boxes'],res_nuevo['labels']):
            trazos.rectangle(caja.tolist(),outline='red',width=3)
            trazos.text((float(caja[0]),float(caja[1])),clases[etiqueta],fill='red')
        ejes[0].imshow(dibujo)
        if res_nuevo['board'] is not None:
            rect = cv2.warpPerspective(np.array(foto_nueva),res_nuevo['board']['H'],(512,512))
            ejes[1].imshow(dibujar_cuadricula(rect))
            mostrar_tabla(pd.DataFrame(res_nuevo['grid'],index=range(8),columns=range(8)))
        else:
            ejes[1].text(.5,.5,'Localització fallida',ha='center')
        for eje in ejes: eje.axis('off')
        plt.tight_layout()
        guardar_figura(f'foto_propia_{abs(nuevo_id)}.png')
        guardar_predicciones({nuevo_id:res_nuevo},{nuevo_id:pred_nueva},f'propia_{abs(nuevo_id)}')


    # BLOQUE 22 · Generar el borrador de informe y la copia de resultados
    # Los datos y resultados permanecen en la carpeta elegida con --salida.
    # Completa el análisis de errores, las conclusiones y las contribuciones del informe.
    print('\n--- Bloque 22 · Generar el borrador de informe y la copia de resultados ---')

    def texto_tabla(nombre):
        ruta = RESULTADOS / nombre
        if not ruta.exists():
            return 'Pendiente de ejecutar la evaluación correspondiente.'
        return '```text\n'+pd.read_csv(ruta).to_string(index=False)+'\n```'

    def texto_json(nombre):
        ruta = RESULTADOS / nombre
        if not ruta.exists():
            return 'Pendiente de ejecutar la evaluación correspondiente.'
        return '```json\n'+ruta.read_text()+'\n```'

    informe = f"""# Anàlisi automàtica d’un tauler d’escacs

## Objectiu i sistema
Localitzem el tauler en una foto, detectem les peces amb una classe genèrica,
classifiquem els retalls originals en 12 classes i assignem els punts de suport a una graella de 8 × 8.

## Dades i protocol
Roboflow Universe, New Dataset, versió 2, COCO JSON, llicència CC BY 4.0 segons el guió.
2.077 imatges i 43.142 peces. Categoria buida Chess-Pieces exclosa.
Les peces capturades fora del tauler no estan anotades.
Manifest a particions_escacs.csv. Separació de 14/3/3 grups, fixada abans dels retalls.
Validació per seleccionar variants, resolució i llindars. Test reservat per a l’avaluació final.
SHA256 de fitxers i píxels, pHash i revisió visual per detectar duplicats evidents.

{texto_tabla('resum_particions.csv')}

{texto_tabla('classes_particions.csv')}

## Preprocessament i resolució
Retalls RGB dels originals, límits enters floor/ceil, proporció conservada amb PIL ImageOps.pad,
interpolació bicúbica, marge gris i mida 96 × 96. Normalització 1/255 dins la CNN.
S’han comprovat les dimensions reals i s’han mostrat caixes abans i després del reescalat.
El localitzador redueix l’amplada mantenint la proporció, transforma les cantonades a l’original
i rectifica el pla a 512 × 512. El detector aplica letterbox i retorna les caixes a l’original.

{texto_tabla('sensibilitat_resolucio_validacio.csv')}

## Mètodes
CNN base de dues convolucions, pooling, flatten, densa de 32 i softmax de 12 classes, des de zero.
Variant amb la mateixa arquitectura i pesos de classe inversament proporcionals a la freqüència.
Mateixa llavor, pressupost d’èpoques i optimitzador. Checkpoint de menor pèrdua de validació.
Selecció entre CNN per macro-F1 de validació.
Localitzador Canny, segments Hough agrupats per orientació i candidats de quatre línies o contorns.
Base segons superfície, contrast i suport de vores. Variant amb alternança de caselles i regularitat de vores interiors.
Es comparen amplades 512/640 i es valoren manualment 20 imatges de validació dels tres grups.
Detector YOLOv8n inicialitzat amb pesos COCO d’Ultralytics i ajustat a una classe peça.
Punt de suport definit amb una fracció de l’alçada, seleccionada amb validació.
Conflictes resolts per confiança del detector i fronteres pròximes marcades com ambigües.
Si falla el tauler, es mantenen deteccions i classificació, amb graella pendent.

## Experiments i resultats

### CNN en validació
{texto_tabla('comparacio_cnn_validacio.csv')}

### Localització, valoració manual de validació
{texto_tabla('comparacio_localitzador.csv')}

### Detector, selecció amb validació
{texto_tabla('comparacio_detector_validacio.csv')}

### Selecció del punt de suport
{texto_tabla('comparacio_suport_validacio.csv')}

### CNN sobre retalls de test
{texto_json('classificacio_test.json')}

### Detector, filtratge i sistema complet sobre test
{texto_tabla('metriques_sistema_test.csv')}

### CNN sobre deteccions conservades emparellades geomètricament
{texto_json('cnn_deteccions_test.json')}

### Tauler, valoració manual de test
{texto_tabla('valoracio_manual_tauler_test.csv')}

Les mètriques de detecció sumen TP, FP i FN globalment. Correspondència un a un amb IoU ≥ 0,5,
maximitzant primer el nombre de parelles i després IoU. El sistema complet exigeix també tipus i color correctes.
Accuracy i macro-F1 de classificació es calculen sobre les 12 etiquetes.
La graella es valida visualment, perquè no hi ha posicions de referència de les caselles.

## Anàlisi d’errors
Completeu amb les figures generades. Expliqueu almenys un encert i una fallada de cada component,
les omissions, duplicats, falsos positius exteriors, errors de tipus/color i conflictes de casella.
Descriviu com la perspectiva i les oclusions afecten la localització i la propagació d’errors.
Compareu histogrames, perfils i Fourier abans i després de rectificar, amb les figures analisi_fourier_*.png.
No interpreteu els recomptes visuals com una exactitud geomètrica.

## Conclusions i limitacions
Completeu amb els resultats reals de l’execució. Justifiqueu les decisions de resolució i recursos
amb les taules i figures. Indiqueu quines millores estan avalades pels experiments.

## Reproductibilitat i contribucions
Configuració final i versions a configuracio_final.json. Pesos, mapatge, manifest i prediccions inclosos.
Completeu les contribucions de cada membre i el suport rebut de recursos externs, inclosa l’assistència de codi.

## Fonts
- Dades i llicència segons el guió https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2
- TensorFlow i Keras https://keras.io/api/
- OpenCV https://docs.opencv.org/4.x/
- Ultralytics YOLOv8 i pesos COCO https://docs.ultralytics.com/models/yolov8/
- Entrenament i predicció https://docs.ultralytics.com/modes/train/ i https://docs.ultralytics.com/modes/predict/
- SciPy linear_sum_assignment https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html
- ImageHash https://github.com/JohannesBuchner/imagehash
    """
    (RESULTADOS / 'informe_esborrany.md').write_text(informe,encoding='utf-8')
    # Registra dependencias para reproducir el entorno.
    import subprocess
    with (RESULTADOS / 'versions_pip.txt').open('w') as f:
        subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
    archivo_resultados = shutil.make_archive(str(RAIZ / 'resultats_escacs'),'zip',root_dir=RAIZ,base_dir='resultats')
    print('Tamaño de la copia:',round(Path(archivo_resultados).stat().st_size/1024**2,1),'MB')
    print('Copia de resultados:', archivo_resultados)


if __name__ == '__main__':
    main()

