# Anàlisi automàtica d’un tauler d’escacs

Projecte acadèmic de visió per computador per analitzar imatges de taulers d’escacs. El punt d’entrada principal és [`projecte_escacs_complet.py`](./projecte_escacs_complet.py). El pipeline prepara les dades COCO, classifica retalls de peces, localitza el tauler, detecta peces i integra les prediccions en una graella de 8 × 8.

## Resultats principals

L’avaluació final es va executar sobre els grups de test reservats (306 imatges i 6.258 peces), després de seleccionar la configuració amb validació:

| Component | Resultat de test |
|---|---:|
| CNN sobre retalls anotats | Accuracy 97,67%; macro-F1 96,97% |
| Detector, abans del filtre espacial | Precisió 99,84%; recall 99,86%; F1 99,85% |
| Detector, després del filtre espacial | Precisió 99,92%; recall 94,41%; F1 97,08% |
| Sistema complet, F1 de caixa i classe pre-graella | Precisió 96,99%; recall 91,64%; F1 94,24% |
| Revisió original de la localització | 13 correctes, 7 parcials de 20 taulers |

Una revisió retrospectiva assistida per IA, amb criteri més estricte, va valorar la localització com a 14 parcials i 6 incorrectes de 20 taulers de test. És una inspecció qualitativa diferent, no una nova execució ni una mètrica geomètrica. El filtre redueix els falsos positius però també descarta deteccions reals. El dataset no inclou etiquetes de les 64 caselles; aquestes valoracions no són exactitud de graella.

## Comparació experimental de la regla de cobertura

A més dels resultats del pipeline principal, s’ha comparat offline la regla `cobertura` amb `base_512` a partir de prediccions desades. Els CSV d’origen són `resultats/comparacio_cnn_validacio.csv`, `resultats/resum.csv` i `resultats/resum_test.csv`; aquests fitxers generats no es versionen al repositori. Els scripts de `experiments/` necessiten també el COCO original i el paquet de resultats de l’execució corresponent. No s’ha tornat a entrenar cap model per obtenir aquesta comparació.

| Mesura | Base | Cobertura | Diferència |
|---|---:|---:|---:|
| Detector, F1 de validació | 97,18% | 98,28% | +1,10 punts |
| Detector, F1 de test | 97,08% | 97,94% | +0,86 punts |
| Caixes emparellades amb classe correcta, F1 de test | 94,24% | 95,09% | +0,85 punts |
| Conflictes de casella registrats en test | 457 | 176 | −281 |

La mètrica «caixes emparellades amb classe correcta» aplica IoU i classe a les deteccions; **no** mesura si les 64 caselles són correctes. No hi ha anotacions de casella de referència. Els 457 conflictes de Base i els 1.465 punts ambigus registrats al pipeline original són diagnòstics diferents, no una mètrica d’exactitud; el resum de cobertura només reporta 176 conflictes. A més, el test ja s’havia examinat amb `base_512`; per tant, aquesta comparació retrospectiva no és una avaluació cega independent i no s’ha d’utilitzar per reajustar el sistema.

### CNN ponderada: validació

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Base | 98,82% | 98,13% |
| Ponderada | 98,93% | 98,51% |

```mermaid
xychart-beta
    title "Macro-F1 de la CNN a validació"
    x-axis ["Base", "Ponderada"]
    y-axis "Macro-F1 (%)" 97 --> 100
    bar [98.13, 98.51]
```

### Valoració visual de localització: validació

| Configuració | Correctes | Parcials | Incorrectes |
|---|---:|---:|---:|
| `base_512` | 16 | 0 | 4 |
| `base_640` | 12 | 8 | 0 |
| `regularitat_512` | 14 | 6 | 0 |
| `regularitat_640` | 10 | 10 | 0 |

### F1 del detector: Base i cobertura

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

La revisió visual de `base_512` al test va donar 13 correctes, 7 parcials i 0 incorrectes en l’avaluació original; la revisió retrospectiva estricta assistida per IA va donar 0 correctes, 14 parcials i 6 incorrectes. Són dos criteris qualitatius diferents, no una mètrica d’exactitud geomètrica.

| Revisió de `base_512` en 20 imatges de test | Correctes | Parcials | Incorrectes |
|---|---:|---:|---:|
| Valoració original del pipeline | 13 | 7 | 0 |
| Revisió retrospectiva estricta assistida per IA | 0 | 14 | 6 |

### Exemple de graella predita

Exemple real de `graelles_test.json`, imatge ID 537. Les files es mostren de dalt a baix i les columnes d’esquerra a dreta; `—` indica una casella buida. La imatge d’entrada no és dins del paquet, així que no s’hi associa cap fotografia ni es valora la correcció de les caselles.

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

### Reproducció dels experiments

Els scripts necessiten el ZIP COCO i l’arxiu original `resultats_escacs.zip` amb prediccions i pesos; aquests paquets no es distribueixen aquí. Executa’ls des d’una carpeta temporal perquè generen CSV/JSON al directori actual i no s’afegeixin accidentalment al repositori:

```powershell
$work = Join-Path $env:TEMP "piv-experiments"
New-Item -ItemType Directory -Force $work | Out-Null
Copy-Item .\experiments\*.py $work
Push-Location $work
python .\comparar_validacio.py --dades "C:\ruta\New Dataset.v2i.coco.zip" --resultats "C:\ruta\resultats_escacs.zip" --sortida .\comparacio_validacio
Push-Location .\comparacio_validacio
python ..\verificar.py
Pop-Location
python .\geometria_test.py "C:\ruta\resultats_escacs.zip" "C:\ruta\New Dataset.v2i.coco.zip"
python .\cnn_test.py "C:\ruta\resultats_escacs.zip" "C:\ruta\New Dataset.v2i.coco.zip"
python .\avaluar_test.py "C:\ruta\resultats_escacs.zip" "C:\ruta\New Dataset.v2i.coco.zip"
Pop-Location
```

La memòria del projecte és [`INFORME_FINAL.md`](./INFORME_FINAL.md). L’avís d’atribució de dades és a [`ATRIBUCIO_DADES.txt`](./ATRIBUCIO_DADES.txt). Els CSV, models i figures complets es conserven al paquet de resultats local; no s’inclouen en aquest repositori.

## Requisits

- Windows 10 o 11 i Python 3.11.
- Visual Studio Code amb l’extensió Python de Microsoft.
- Espai de disc suficient per al conjunt de dades, les dades preparades, els models i els resultats. El ZIP ocupa aproximadament 1,82 GB; l’entrenament i les sortides requereixen espai addicional.
- Una còpia autoritzada de `New Dataset.v2i.coco.zip`. El conjunt de dades no es distribueix amb el repositori.

## Preparació a Windows / VS Code

1. Clona el repositori i obre la carpeta del projecte a VS Code.
2. Descarrega el conjunt de dades des d’una font autoritzada i desa `New Dataset.v2i.coco.zip` a l’arrel del projecte, al mateix nivell que `projecte_escacs_complet.py`.
3. Obre un terminal PowerShell a VS Code i crea l’entorn:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python --version
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   Si PowerShell no permet activar l’entorn, executa les ordres amb `.\.venv\Scripts\python.exe`. A VS Code, selecciona aquest intèrpret amb **Python: Select Interpreter**.

4. Executa el pipeline:

   ```powershell
   python projecte_escacs_complet.py
   ```

   Per a una execució sense finestres gràfiques (les figures es desen per revisar-les després):

   ```powershell
   python projecte_escacs_complet.py --sin-ventanas
   ```

   La descàrrega dels pesos inicials de YOLOv8n d’Ultralytics pot requerir connexió a Internet. Per consultar opcions:

   ```powershell
   python projecte_escacs_complet.py --help
   ```

## Etapes del pipeline

1. **Lectura i comprovació de dades:** valida el ZIP COCO, les anotacions, les imatges i les classes.
2. **Partició i auditoria:** conserva la separació per grups definida al codi, amb llavor 42, i comprova possibles duplicats. L’auditoria de l’execució no va trobar duplicats exactes ni parelles amb pHash de distància igual o inferior a 2. Si hi ha candidats a duplicat, demana que es revisin abans de continuar.
3. **Preparació:** crea un catàleg i retalls RGB de 96 × 96 amb farciment gris.
4. **Classificació:** entrena dues CNN des de zero (base i ponderada), les compara amb validació i selecciona el model per macro-F1. També calcula matrius de confusió i sensibilitat a la resolució.
5. **Localització del tauler:** compara quatre variants heurístiques. El programa mostra o desa imatges perquè una persona valori 20 exemples de validació per variant (`c` = correcte, `p` = parcial, `i` = incorrecte); aquestes valoracions decideixen quina variant s’utilitza.
6. **Detecció i integració:** prepara les etiquetes, entrena YOLOv8n, selecciona configuració amb validació, classifica les deteccions, intenta rectificar el tauler i assigna les peces a les caselles.
7. **Avaluació final:** després de congelar les decisions basades en validació, el programa demana escriure `TEST` per avaluar el conjunt de test. També demana valorar manualment 20 imatges de test. No s’han d’utilitzar aquests resultats per ajustar el model o els llindars.
8. **Informe i empaquetatge:** genera un esborrany d’informe, versions de paquets i un ZIP dels resultats. Cal completar les conclusions, l’anàlisi d’errors i les contribucions abans de lliurar.

El pipeline és interactiu i l’entrenament (dues CNN i el detector) pot trigar força, especialment sense GPU. No substitueix les valoracions humanes per una estimació automàtica: cal revisar les figures i introduir les respostes demanades.

## Rutes i resultats

Per defecte, les dades preparades, els models i els resultats es desen a `trabajo_escacs/`:

- `trabajo_escacs/originals/`: imatges extretes del ZIP.
- `trabajo_escacs/retalls_96/` i `trabajo_escacs/detector_dades/`: retalls i dades del detector.
- `trabajo_escacs/resultats/`: models, mètriques, matrius de confusió, figures, configuracions i esborrany de l’informe.
- `trabajo_escacs/resultats_escacs.zip`: còpia comprimida dels resultats.

El ZIP complet de resultats no es puja a GitHub per la seva mida. Comparteix-lo separadament amb el teu equip mitjançant un espai autoritzat i comprova les condicions de llicència abans de distribuir dades o pesos. Si conté imatges originals, retalls o figures derivades, inclou-hi l’avís d’atribució i els avisos originals de l’exportació.

Es poden indicar altres rutes:

```powershell
python projecte_escacs_complet.py --zip "D:\dades\New Dataset.v2i.coco.zip" --salida "D:\resultats\escacs"
python projecte_escacs_complet.py --foto "D:\fotos\tauler.jpg"
```

Les dades, pesos i resultats generats localment no s’inclouen automàticament al repositori. Comprova les condicions de llicència i les instruccions del curs abans de distribuir el conjunt de dades o models preentrenats.

## Abast i limitacions

El projecte avalua la classificació de retalls anotats, la detecció en imatges i una integració experimental amb una graella de tauler. La graella es revisa visualment perquè el conjunt no proporciona posicions de casella de referència. Els resultats depenen de les dades, l’entorn i els recursos de còmput; l’execució i l’esborrany generat no substitueixen la interpretació dels resultats ni l’informe final de l’equip.
