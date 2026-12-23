# Anàlisi automàtica d’un tauler d’escacs

**Repositori GitHub:** [Bernat-Garcia-Bahi/Pawn-to-Pixel](https://github.com/Bernat-Garcia-Bahi/Pawn-to-Pixel)

**Assignatura:** Image and Video Processing (PIV), Telecom BCN · UPC

**Autors:** Bernat Garcia Bahi i Alex de Jesus Monteagudo

**Execució avaluada:** 15 de desembre de 2026

**Punt d’entrada:** [`projecte_escacs_complet.py`](./projecte_escacs_complet.py)

> ## Contribucions i assistència

- **Bernat Garcia Bahi:** execució del pipeline, entrenament i avaluació dels models, i recopilació i lliurament del paquet de resultats.
- **Alex de Jesus Monteagudo:** seguiment del desenvolupament, preparació i actualització del repositori, coordinació de la revisió del codi i de l’informe.
- **Assistència de ChatGPT, segons la declaració de l’equip:** generació i revisió de codi, suport en la comprovació i interpretació dels resultats i redacció de l’informe. Els autors han de poder explicar les decisions i el funcionament del sistema; no s’atribueixen als alumnes tasques de programació manual que s’hagin generat amb aquesta eina.

## Resum

El sistema combina una CNN de 12 classes per classificar retalls, heurístiques per localitzar i rectificar el tauler, YOLOv8n per detectar peces i una etapa d’integració que assigna les deteccions a una graella de 8 × 8.

Sobre el test, la CNN obté **97,67% d’accuracy i 96,97% de macro-F1**. El detector sense filtratge espacial obté **99,85% de F1**; després del filtre, el F1 és **97,08%**. El sistema complet obté **94,24% de F1**. La valoració original de la localització va classificar 13 de 20 taulers com a correctes i 7 com a parcials. Una revisió retrospectiva assistida per IA i amb criteri visual més estricte els va classificar com a 14 parcials i 6 incorrectes. No es calcula exactitud numèrica de la graella perquè no hi ha ground truth de les caselles.

## Dades i protocol

El dataset COCO de Roboflow Universe, versió 2, conté 2.077 imatges i 43.142 peces anotades en 12 classes de tipus i color. Les peces de fora del tauler no estan anotades. La separació es va fer per grups d’imatges amb llavor 42, abans d’extreure retalls, per evitar que variants de la mateixa fotografia apareguin en particions diferents.

| Partició | Grups | Imatges | Peces |
|---|---:|---:|---:|
| Entrenament | 14 | 1.462 | 30.632 |
| Validació | 3 | 309 | 6.252 |
| Test | 3 | 306 | 6.258 |

Els grups de test són G000, G022 i G042. Les decisions de model i llindars es van seleccionar amb validació; el test es va reservar per a l’avaluació final.

## Mètodes i decisions

### Classificació

Els retalls s’escalen a 96 × 96 píxels mantenint la proporció i afegint marge quan cal. Es van comparar una CNN base i una variant amb pesos de classe. A validació, la variant ponderada va obtenir macro-F1 **0,9851**, davant **0,9813** de la base, i va ser seleccionada. Això justifica la decisió amb validació, sense ajustar-la al test.

### Localització i rectificació

Es van comparar quatre variants heurístiques, a amplades de 512 i 640 píxels, amb 20 valoracions manuals per variant sobre validació. `base_512` va obtenir 16 valoracions correctes i 4 incorrectes; les altres variants no van superar aquest nombre de valoracions correctes. Per això es va seleccionar `base_512`.

| Configuració | Correctes | Parcials | Incorrectes |
|---|---:|---:|---:|
| `base_512` | 16 | 0 | 4 |
| `base_640` | 12 | 8 | 0 |
| `regularitat_512` | 14 | 6 | 0 |
| `regularitat_640` | 10 | 10 | 0 |

La rectificació utilitza quatre cantonades i una homografia a 512 × 512. Els histogrames, perfils de projecció i espectres de Fourier s’utilitzen per comparar candidats, no com a prova suficient que el tauler s’hagi localitzat bé. No hi ha cantonades de referència per calcular un error geomètric.

La revisió retrospectiva més estricta de les figures guardades va valorar `base_512` com a 0 correctes, 15 parcials i 5 incorrectes en validació, i 0 correctes, 14 parcials i 6 incorrectes en test. Són puntuacions qualitatives assistides per IA, no una nova execució ni etiquetes geomètriques de referència. Es conserven també les valoracions originals de validació i test. La configuració seleccionada no es canvia després d’haver examinat el test.

### Detecció i integració

YOLOv8n es va ajustar a una classe genèrica «peça». La configuració seleccionada amb validació és `imgsz=640`, `nms_iou=0,6` i `conf=0,4`; el filtre espacial utilitza una fracció de suport de `0,85`. La taula de validació dona el mateix resultat per a fraccions 0,85, 0,90 i 0,95, de manera que es va emprar com a criteri de desempat.

Les deteccions s’emparellen un a un amb les anotacions, amb IoU ≥ 0,5. Les mètriques de detecció es calculen globalment sumant TP, FP i FN. El sistema complet exigeix també classe correcta.

## Resultats

### CNN sobre retalls anotats de test

| Mostres | Accuracy | Macro-F1 | Error de tipus | Error de color |
|---:|---:|---:|---:|---:|
| 6.258 | 97,67% | 96,97% | 2,32% | 0,096% |

La matriu de confusió mostra que els errors més freqüents són entre tipus de peça del mateix color. Alguns exemples són peó negre → torre negra (19), cavall negre → torre negra (12), cavall blanc → peó blanc (11) i peó blanc → cavall blanc (11). Les confusions entre colors són molt menys freqüents. Aquest patró concorda amb l’error de tipus superior a l’error de color.

### Detector i sistema complet sobre test

| Etapa | TP | FP | FN | Precisió | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Detector sense filtre espacial | 6.249 | 10 | 9 | 99,84% | 99,86% | 99,85% |
| Detector amb filtre espacial | 5.908 | 5 | 350 | 99,92% | 94,41% | 97,08% |
| Sistema complet, F1 de caixa i classe pre-graella | 5.735 | 178 | 523 | 96,99% | 91,64% | 94,24% |

El filtre espacial elimina 5 falsos positius, però també redueix el nombre de deteccions correctes de 6.249 a 5.908 i augmenta els falsos negatius. És una precisió lleugerament superior a canvi d’un recall inferior. En la integració, classificació, filtratge i assignació a casella acumulen errors; per això el resultat complet és inferior al detector aïllat.

Sobre les 5.908 deteccions filtrades i emparellades, la CNN obté accuracy **97,05%** i macro-F1 **95,74%**. L’error de tipus és 2,91% i el de color, 0,12%.

### Comparació offline de la regla de cobertura

Després de l’avaluació principal es va comparar offline `cobertura` amb `base_512`, a partir de prediccions desades. Les xifres següents provenen de `resultats/comparacio_cnn_validacio.csv`, `resultats/resum.csv` i `resultats/resum_test.csv` del paquet del company; aquests fitxers no s’afegeixen al repositori. No s’ha tornat a entrenar cap model.

| Mesura | Base | Cobertura | Diferència |
|---|---:|---:|---:|
| Detector, F1 de validació | 97,18% | 98,28% | +1,10 punts |
| Detector, F1 de test | 97,08% | 97,94% | +0,86 punts |
| Caixes emparellades amb classe correcta, F1 de test | 94,24% | 95,09% | +0,85 punts |
| Conflictes de casella registrats en test | 457 | 176 | −281 |

```mermaid
xychart-beta
    title "F1 del detector a validació"
    x-axis ["Base", "Cobertura"]
    y-axis "F1 (%)" 95 --> 100
    bar [97.18, 98.28]
```

```mermaid
xychart-beta
    title "F1 del detector a test"
    x-axis ["Base", "Cobertura"]
    y-axis "F1 (%)" 95 --> 100
    bar [97.08, 97.94]
```

| Test | TP | FP | FN | F1 |
|---|---:|---:|---:|---:|
| Base, detecció | 5.908 | 5 | 350 | 97,08% |
| Cobertura, detecció | 6.010 | 5 | 248 | 97,94% |
| Base, detecció i classe correcta | 5.735 | 178 | 523 | 94,24% |
| Cobertura, detecció i classe correcta | 5.835 | 180 | 423 | 95,09% |

```mermaid
xychart-beta
    title "F1 de caixes emparellades amb classe correcta"
    x-axis ["Base", "Cobertura"]
    y-axis "F1 (%)" 90 --> 100
    bar [94.24, 95.09]
```

```mermaid
xychart-beta
    title "Conflictes registrats en les graelles de test"
    x-axis ["Base", "Cobertura"]
    y-axis "Conflictes" 0 --> 500
    bar [457, 176]
```

La mètrica «detecció i classe correcta» compta caixes emparellades per IoU i classe; **no** és una mesura d’exactitud de les 64 caselles. Els 457 conflictes i 1.465 punts de suport ambigus són diagnòstics del pipeline Base original, no mètriques d’exactitud; el resum offline de cobertura només inclou el recompte de conflictes. El test ja s’havia examinat amb `base_512`, de manera que aquesta comparació retrospectiva no és una avaluació cega independent. No s’han d’utilitzar aquests resultats per reajustar el sistema. La regla de cobertura es manté com a experiment offline: el codi principal del repositori no s’ha substituït.

### Revisió visual del tauler

La valoració original del pipeline per a `base_512` va ser **13 correctes, 7 parcials i 0 incorrectes** en 20 imatges de test. En la revisió retrospectiva posterior, amb un criteri més estricte, la valoració assistida per IA va ser **0 correctes, 14 parcials i 6 incorrectes**. Es reporten totes dues per fer explícita la diferència de criteri. La segona valoració no és una nova execució ni una etiqueta de ground truth; les dues són inspeccions qualitatives d’una mostra petita, no una estimació d’accuracy geomètrica ni de casella exacta.

| Revisió de `base_512` sobre 20 imatges de test | Correctes | Parcials | Incorrectes |
|---|---:|---:|---:|
| Valoració original del pipeline | 13 | 7 | 0 |
| Revisió retrospectiva estricta assistida per IA | 0 | 14 | 6 |

### Exemple de graella predita

La graella següent és l’entrada de `graelles_test.json` per a la imatge ID 537. Les files són de dalt a baix i les columnes d’esquerra a dreta; `—` indica una casella buida. El paquet del company no inclou la fotografia d’entrada, per tant aquest exemple mostra només la predicció i no permet jutjar-ne l’exactitud.

Les inicials indiquen el tipus (T torre, C cavall, A alfil, R rei, D dama, P peó) i el color (B blanc, N negre).

| Fila | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 |
|---:|---|---|---|---|---|---|---|---|
| 1 | TN | PN | — | — | — | — | PB | TB |
| 2 | — | PN | — | — | — | — | PB | — |
| 3 | AN | PN | CN | AN | — | CB | PB | AB |
| 4 | RN | — | PN | — | — | PB | — | RB |
| 5 | DN | CN | — | PN | — | — | PB | DB |
| 6 | — | — | PN | — | PB | CB | — | — |
| 7 | — | PN | — | — | PB | — | AB | — |
| 8 | TN | PN | — | — | — | PB | — | TB |

El registre automàtic compta 457 conflictes i 1.465 punts de suport ambigus. Són diagnòstics del procés d’assignació, no errors independents ni una mètrica d’exactitud. Les zero «fallades de tauler» indiquen que es va trobar algun candidat en cada imatge, no que la geometria fos sempre correcta.

## Conclusions i limitacions

- La classificació de retalls és sòlida i les confusions afecten sobretot el tipus de peça, no el color.
- El detector genèric funciona molt bé abans del filtre. El filtratge i la integració són els punts on més es perden deteccions; és el principal compromís que cal explicar.
- La localització és la principal limitació: la revisió retrospectiva més estricta va marcar 14 taulers de test com a parcials i 6 com a incorrectes, en contrast amb la valoració original més permissiva. Sense anotacions de cantonades o caselles, cap de les revisions permet afirmar una precisió geomètrica o d’estat del tauler.
- El conjunt no anota peces fora del tauler. Les mètriques no mesuren, per tant, la detecció d’aquestes peces.
- Els resultats provenen de tres grups de test d’un únic dataset. No garanteixen el mateix rendiment en fotografies d’altres fonts.
- La CNN sobre retalls anotats no equival a classificar correctament peces en una imatge completa; el resultat end-to-end és la mètrica pertinent per al sistema integrat.

No es van utilitzar els resultats de test per triar configuracions. No es recomana continuar ajustant el sistema sobre aquest test; qualsevol millora nova s’hauria de justificar amb validació o amb un conjunt de test nou.

## Reproductibilitat i material de suport

La configuració final utilitza llavor 42, Python 3.11.9, TensorFlow 2.22.0, OpenCV 5.1.0, Ultralytics 8.3.250 i PyTorch 2.15.0+cpu. El registre del detector indica aproximadament 7.764 segons per a l’última sessió, no necessàriament el temps acumulat de tot l’entrenament, que es va reprendre en diverses sessions. Les dependències instal·lables són a [`requirements.txt`](./requirements.txt); les versions capturades i els artefactes detallats són al paquet local `trabajo_escacs/resultats_escacs.zip`, que no es versiona perquè ocupa aproximadament 146 MB. `requirements.txt` no fixa la versió d’OpenCV; per tant, l’entorn instal·lat no queda garantit a 5.1.0, i l’enllaç de documentació del codi apunta a la branca 4.x.

El repositori no inclou el dataset ni els pesos generats. Cal obtenir les dades d’una font autoritzada i verificar les condicions d’atribució i distribució abans de compartir-les. Les figures i taules detallades (matrius de confusió, corbes, errors i Fourier) es conserven al paquet de resultats per compartir separadament. Si un ZIP compartit conté imatges originals, retalls o figures derivades, incloeu-hi [`ATRIBUCIO_DADES.txt`](./ATRIBUCIO_DADES.txt) i els avisos originals de l’exportació.

### Atribució i distribució

La font declarada és *New Dataset*, versió 2, Roboflow Universe, espai identificat com a `test-t6dds` ([fitxa del conjunt](https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2)). El guió de l’assignatura indica la llicència [Creative Commons Reconeixement 4.0 Internacional (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Les modificacions inclouen partició per grups, extracció i redimensionament de retalls, conversió d’anotacions COCO i figures amb prediccions.

La fitxa de la font i els avisos de l’exportació original no s’han verificat directament en aquesta revisió. Abans de redistribuir un paquet amb dades o imatges derivades, comproveu el README original de Roboflow i conserveu el creador o les parts designades, la cita, els avisos de drets i llicència i la indicació de modificacions prèvies. La llicència de les dades no determina automàticament les condicions dels pesos, el codi o els models preentrenats; reviseu-les separadament.

### Fonts

- Dataset i llicència indicats al guió: [Roboflow Universe, New Dataset v2](https://universe.roboflow.com/test-t6dds/new-dataset-lv9sg/dataset/2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Keras](https://keras.io/api/), [OpenCV](https://docs.opencv.org/4.x/) i [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/).
- [Ultralytics train](https://docs.ultralytics.com/modes/train/), [predict](https://docs.ultralytics.com/modes/predict/) i [SciPy `linear_sum_assignment`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html).
