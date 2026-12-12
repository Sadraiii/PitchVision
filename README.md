# PitchVision

PitchVision er en lokal Streamlit-app, der analyserer optagelser af fodboldkampe. Appen finder
personer og bold i videoen med YOLO, følger personerne over tid (tracking), foreslår
holdtilknytning ud fra trøjefarver og laver statistik, heatmaps, datakvalitetshændelser og en
Markdown-rapport. Alt kører og gemmes på din egen computer.

> **Status:** MVP. Statistikken er *niveau 1*: den beskriver, hvad detektoren så i billedet.
> Den beskriver ikke, hvad der skete i kampen.

---

## Indhold

1. [Hvad er PitchVision?](#hvad-er-pitchvision)
2. [Hardwarekrav](#hardwarekrav)
3. [Installation](#installation)
4. [Opstart](#opstart)
5. [Brug trin for trin](#brug-trin-for-trin)
6. [Kommandolinje](#kommandolinje)
7. [Konfiguration](#konfiguration)
8. [Hvor gemmes data, og hvordan slettes de?](#hvor-gemmes-data-og-hvordan-slettes-de)
9. [Statistik og datakvalitet](#statistik-og-datakvalitet)
10. [Holdidentifikation](#holdidentifikation)
11. [Arkitektur](#arkitektur)
12. [Test](#test)
13. [Fejlfinding](#fejlfinding)
14. [Anbefalinger til testdata](#anbefalinger-til-testdata)
15. [Roadmap](#roadmap)
16. [Licens](#licens)

---

## Hvad er PitchVision?

### Formål

PitchVision skal give trænere, analytikere og klubber et lokalt værktøj til at gennemgå
kampvideoer. Det skal være ærligt om, hvor sikre tallene er. Hver måling har en metode, en
kategori og en kvalitetsvurdering. Hvis noget ikke kan beregnes pålideligt, vises værdien som
*ukendt* i stedet for et gæt.

### Hvad MVP'en kan

- Oprette, redigere og slette kampe (hjemmehold, udehold, dato, turnering, varighed, noter).
- Uploade en MP4-video pr. kamp. Originalen gemmes uændret.
- Køre analysen i en separat baggrundsproces med fremdriftsvisning. Du kan skifte side eller
  stoppe analysen undervejs.
- Detektere personer (COCO-klassen `person`) og bold (COCO-klassen `sports ball`) med
  Ultralytics YOLO (`yolo11n.pt` som standard).
- Tracke personer med Ultralytics' ByteTrack. BoT-SORT kan vælges i stedet. Bolden bliver kun
  detekteret, ikke tracket, og der gemmes højst én bold pr. frame.
- Foreslå holdtilknytning ud fra trøjefarver (k-means). Du kan rette forslaget manuelt og
  genberegne resultaterne uden at køre YOLO igen.
- Lave en annoteret video med bokse, track-ID'er og holdfarver.
- Lave heatmaps for alle spillere, for hvert hold og for de 12 længste tracks.
- Beregne niveau 1-statistik med kvalitet (god, usikker eller utilstrækkelig) og forsigtige,
  regelbaserede fortolkninger.
- Finde datakvalitetshændelser automatisk: perioder uden detekterede spillere og perioder uden
  synlig bold. Du kan registrere fodboldhændelser (skud, mål, hjørnespark osv.) manuelt, bekræfte
  eller afvise dem og eksportere klip.
- Generere en Markdown-rapport, som kan downloades alene eller som ZIP sammen med heatmaps.

### Hvad PitchVision **ikke** lover

- **Ingen præcis boldbesiddelse, ingen afleveringer, ingen taktisk analyse.** MVP'en beregner
  ikke boldbesiddelse, afleveringer eller formationer. Fortolkningerne beskriver kun registrerede
  data, fx "registrerede positioner var oftere i venstre tredjedel af billedet".
- **Positioner er billedkoordinater.** Alle positioner er pixels eller andele (0–1) af billedet.
  Der er ingen kalibrering til banen (homografi). Når kameraet panorerer eller zoomer, ændrer
  billedpositionen sig, også selv om spilleren står stille. "Venstre tredjedel" betyder venstre
  del af *billedet*, ikke af banen.
- **"Spiller" betyder detekteret person.** COCO-modellen skelner ikke mellem spillere, dommere,
  målmænd, trænere og tilskuere.
- **Et track er ikke en spiller.** Den samme person kan få flere track-ID'er (ID-skift), og
  "synlig tid" er ikke spilletid.
- **Ingen tal skal generaliseres fra én video.** Kvaliteten afhænger meget af kameravinkel,
  opløsning, lys og trøjefarver.

---

## Hardwarekrav

| | Minimum | Anbefalet |
|---|---|---|
| **CPU** | 64-bit, 4 kerner | Nyere 6–8 kerner |
| **RAM** | 8 GB | 16 GB, især til lange videoer eller `imgsz` 1280 |
| **Disk** | Ca. 5 GB til Python-miljø og PyTorch, plus plads til videoer | Videoens størrelse × ca. 2, fordi annoteret video, heatmaps og klip kommer oveni |
| **GPU** | Ikke nødvendig. CPU er standard. | NVIDIA-GPU med CUDA eller Apple Silicon (MPS) giver langt hurtigere analyse |
| **OS** | Windows 10/11, macOS, Linux | |

RAM- og disktallene er vejledende skøn, ikke målinger.

### GPU (valgfrit)

- **Beregningsenhed `auto`** (standard) vælger `cuda`, hvis PyTorch kan se en NVIDIA-GPU. Ellers
  vælges `mps` (Apple Silicon), og ellers `cpu`. Beder du om `cuda` eller `mps` på en maskine
  uden den enhed, falder appen tilbage til CPU og logger en advarsel.
- **NVIDIA/CUDA:** `torch==2.15.0` i `requirements.txt` installerer standard-wheelen fra PyPI.
  På Windows og macOS er det CPU-udgaven. Vil du bruge GPU, skal du **først** installere `torch`
  og `torchvision` fra [pytorch.org](https://pytorch.org/get-started/locally/) i den udgave, der
  passer til din CUDA-version, og **derefter** køre `pip install -r requirements.txt`.
- **Apple Silicon (M1/M2/M3 …):** Der kræves ingen ekstra installation. `auto` vælger `mps`, hvis
  PyTorch understøtter det på maskinen.

### Forventet behandlingstid

Den eneste måling indtil nu er **ét testklip**. Tallene er derfor et eksempel, ikke en generel
ydelse eller nøjagtighed:

| Måling på ét 10 s tv-klip | Resultat |
|---|---|
| Video | 1920×1080, 25 fps, 10 s |
| Maskine | CPU med 4 kerner, ingen GPU |
| Indstillinger | `yolo11n.pt`, `imgsz` 960, 5 analyserede billeder pr. sekund |
| Detektion og tracking | 6,2 s for 50 frames (ca. 0,12 s pr. frame inkl. tracking) |
| Hele analysen inkl. annoteret video, 15 heatmaps og rapport | Ca. 20 s |
| Detekterede personer pr. frame (gns.) | 25,8 |
| Track-ID'er i alt | 57 |
| Frames med bold detekteret | 34 % |
| Holdforslag (tracks) | 21 hjemme / 17 ude / 16 andet (inkl. folk ved sidelinjen) |

Du kan lave et groft overslag over tiden til detektion og tracking:

```
tid ≈ videolængde_s × analyserede_billeder_pr_s × sekunder_pr_frame
```

På en moderne CPU med 4 kerner og `imgsz` 960 er `sekunder_pr_frame` typisk ca. 0,10–0,15 s. På en
NVIDIA-GPU er den langt lavere.

**Eksempel:** En kamp på 90 min ved 5 billeder/s giver 5 400 s × 5 = **ca. 27 000 frames**.
Ved 0,10–0,15 s pr. frame tager det **ca. 45–70 minutter på CPU**. Annoteret video, heatmaps og
rapport kommer oveni. Tiden afhænger af CPU, `imgsz`, antal personer i billedet og videoens
opløsning, så **tallet varierer**. Start altid med et kort klip (se
[testdata](#anbefalinger-til-testdata)). Siden *Upload & analyse* viser, hvor mange billeder
analysen vil behandle. Under analysen viser fremdriften den estimerede resterende tid.

---

## Installation

Kræver **Python 3.11, 3.12 eller 3.13**. Afhængighederne er låst til bestemte versioner i
`requirements.txt` og er testet på CPU.

### 1. Hent koden og opret et virtuelt miljø

**Windows (PowerShell):**

```powershell
cd sti\til\pitchvision
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

> Får du fejlen "running scripts is disabled", så kør først
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` og prøv igen.

**macOS / Linux:**

```bash
cd sti/til/pitchvision
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. (Kun NVIDIA-GPU) Installér PyTorch med CUDA først

Hent kommandoen til din CUDA-version på [pytorch.org](https://pytorch.org/get-started/locally/).
Den ser fx sådan ud:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu<version>
```

### 3. Installér afhængigheder

```bash
pip install -r requirements.txt
```

### 4. ffmpeg (valgfrit, men anbefalet)

Uden ffmpeg skriver OpenCV den annoterede video som MP4 med codec `mp4v`. Mange browsere kan
ikke afspille den codec. Når ffmpeg findes, omkodes videoen til **H.264**, så den kan afspilles
direkte i appen. Hændelsesklip eksporteres også med ffmpeg, hvis det er installeret. Ellers
bruges OpenCV.

| System | Installation |
|---|---|
| Windows | `winget install Gyan.FFmpeg` (eller hent fra [ffmpeg.org](https://ffmpeg.org/download.html) og læg `bin`-mappen i `PATH`) |
| macOS | `brew install ffmpeg` |
| Debian/Ubuntu | `sudo apt install ffmpeg` |
| Fedora | `sudo dnf install ffmpeg` |

Appen leder efter ffmpeg i `PATH`. Ligger programmet et andet sted, kan du angive stien med
miljøvariablen `FMA_FFMPEG`.

### 5. YOLO-modellen

Standardmodellen `yolo11n.pt` **hentes automatisk** af Ultralytics første gang, en analyse
kører. Det kræver internet én gang. Arbejder du offline, kan du lægge filen i `models/` på
forhånd. Se [`models/README.md`](models/README.md).

---

## Opstart

Aktivér det virtuelle miljø, og kør fra projektmappen:

```bash
streamlit run app.py
```

Appen åbner i browseren, typisk på <http://localhost:8501>. Streamlits indsamling af
brugsstatistik er slået fra i `.streamlit/config.toml`.

---

## Brug trin for trin

Menuen til venstre har en **kampvælger** og en boks, der viser, hvor data gemmes. Siderne
nedenfor arbejder altid på den valgte kamp og dens seneste færdige analyse.

| # | Side | Hvad du gør der |
|---|---|---|
| 1 | **📋 Kampe** | Opret en kamp med hjemmehold, udehold, dato og eventuelt turnering, varighed og noter. Du kan se alle kampe med seneste analysestatus. Den valgte kamp kan redigeres eller slettes. Sletning kræver en bekræftelse og kan ikke ske, mens en analyse kører. |
| 2 | **📤 Upload & analyse** | Upload en MP4-fil, se dens metadata og vælg analyseindstillinger: analyserede billeder pr. sekund (1–25), `imgsz` (640/960/1280), beregningsenhed (auto/CPU/cuda) og eventuelt "Analysér kun de første N sekunder". Tryk **▶️ Start analyse**. Fremdriften opdateres hvert 2. sekund, og analysen kan stoppes med **⏹️ Stop analyse**. Nederst ses en tabel over tidligere kørsler med deres indstillinger. |
| 3 | **🎬 Video** | Faner med den annoterede video fra seneste færdige analyse og den uændrede originalvideo. |
| 4 | **👕 Hold** | Se de foreslåede holdfarver og en tabel med tracks (første/sidste synlige tidspunkt, antal detektioner, hold, sikkerhed og kilde). Du kan rette holdet for enkelte tracks, bytte hjemme og ude for alle tracks og trykke **🔄 Genberegn statistik**. |
| 5 | **📊 Statistik** | Niveau 1-statistik i tre afsnit: *Observeret data*, *Beregnet statistik* og *Forsigtige fortolkninger*. Hver måling har kvalitet, metode og note. Siden har også en graf over detekterede spillere pr. hold over tid. |
| 6 | **🔥 Heatmaps** | Heatmaps for alle spillere, pr. hold eller for et enkelt track. De viser fodpunkter i *billedet*, ikke på banen. |
| 7 | **⏱️ Hændelser** | En tidslinje med automatiske datakvalitetshændelser og manuelle hændelser. Du kan registrere en hændelse manuelt, bekræfte, afvise, redigere eller slette den, afspille den i originalvideoen med valgfri margen og eksportere og downloade et klip. Alle ændringer logges. |
| 8 | **📄 Rapport** | Se Markdown-rapporten og download den som `.md` eller som ZIP med heatmaps. |

**Typisk forløb:** Kampe → opret kamp → Upload & analyse → upload video → kør først på 30–60 s →
tjek Video og Hold → ret hold → Genberegn → kør hele videoen → Statistik, Heatmaps, Hændelser og
Rapport.

Hver analyse får sin egen mappe og sit eget kørselsnummer. En ny analyse overskriver hverken
originalvideoen eller tidligere kørsler. Indstillingerne gemmes på kørslen, så du kan se, hvordan
et resultat blev lavet.

---

## Kommandolinje

Analysen kan køres uden UI. Med `--video` oprettes en ny kamp i databasen, og videoen kopieres
til datamappen. Kildefilen bliver ikke ændret. Kampen kan bagefter ses i appen.

```bash
python -m src.pipeline.run_analysis --video min_kamp.mp4 --home "AB" --away "B93" \
    --max-seconds 30 --sample-fps 5 --imgsz 960 --device cpu
```

Brug `--run-id` til at køre en analysekørsel, der allerede er oprettet. Det er sådan UI'et
starter baggrundsprocessen:

```bash
python -m src.pipeline.run_analysis --run-id 7
```

| Argument | Betydning |
|---|---|
| `--video PATH` | Lokal MP4-fil. Opretter kamp, video og kørsel. Kan ikke bruges sammen med `--run-id`. |
| `--run-id N` | Kør en eksisterende analysekørsel. |
| `--home`, `--away` | Holdnavne. Standard er "Hjemmehold" og "Udehold". |
| `--date` | Kampdato `ÅÅÅÅ-MM-DD`. Standard er dags dato. |
| `--sample-fps` | Analyserede billeder pr. sekund. Standard: `FMA_SAMPLE_FPS`. |
| `--imgsz` | YOLO-inputstørrelse. Standard: `FMA_IMGSZ`. |
| `--device` | `auto`, `cpu`, `cuda` eller `mps`. Standard: `FMA_DEVICE`. |
| `--max-seconds` | Analysér kun de første N sekunder. |

Exitkoden er 0, når analysen lykkes. Kommandoen skriver da stierne til outputmappen, den
annoterede video og rapporten. Exitkoden er 1, hvis analysen fejler, og 2 ved ugyldigt input,
fx hvis videoen ikke kan åbnes.

---

## Konfiguration

Indstillingerne ligger i `config.py` og kan overskrives med miljøvariabler med præfikset `FMA_`.

| Miljøvariabel | Standard | Betydning |
|---|---|---|
| `FMA_DATA_DIR` | `<projekt>/data` | Rodmappe til videoer, analyseresultater, database og logfiler |
| `FMA_MODELS_DIR` | `<projekt>/models` | Mappe med YOLO-vægte |
| `FMA_MODEL` | `yolo11n.pt` | Modelfil i `FMA_MODELS_DIR` eller et navn, som Ultralytics kan hente |
| `FMA_DEVICE` | `auto` | `auto`, `cpu`, `cuda`, `cuda:0` eller `mps` |
| `FMA_SAMPLE_FPS` | `5.0` | Analyserede billeder pr. sekund (standardværdien i UI'et) |
| `FMA_DETECTION_CONF` | `0.25` | Minimum confidence for spillere (personer) |
| `FMA_BALL_CONF` | `0.15` | Minimum confidence for bold. Den er lavere, fordi bolden er lille. |
| `FMA_IMGSZ` | `960` | YOLO-inputstørrelse. UI'et tilbyder 640, 960 og 1280. |
| `FMA_TRACKER` | `bytetrack.yaml` | `bytetrack.yaml` eller `botsort.yaml` |
| `FMA_MAX_UPLOAD_MB` | `4096` | Maksimal videostørrelse i MB. Se også `.streamlit/config.toml`. |
| `FMA_FFMPEG` | (søges i `PATH`) | Sti til ffmpeg, hvis det ikke ligger i `PATH` |

Disse værdier er faste i koden og kan ikke sættes med miljøvariabler: IoU for NMS (0,5), minimum
synlig tid for et "stabilt" track (1 s), heatmap-gitter (64×40) og tilladte filtyper (kun `.mp4`).

**Eksempel:**

```bash
# macOS / Linux
FMA_DATA_DIR=/mnt/stordisk/fodbold FMA_IMGSZ=1280 streamlit run app.py
```

```powershell
# Windows PowerShell
$env:FMA_DATA_DIR = "D:\Fodbold"; $env:FMA_IMGSZ = "1280"; streamlit run app.py
```

### Tips til indstillinger

- **Billeder pr. sekund (`sample_fps`):** Flere billeder pr. sekund giver kortere bevægelser
  mellem frames og dermed mere stabil tracking og færre ID-skift. Til gengæld vokser analysetiden
  lineært. 5 er et kompromis. Brug 2–3 til et hurtigt overblik og 10 eller mere til korte klip,
  hvor tracking er vigtig.
- **`imgsz` og den lille bold:** Bolden fylder ofte kun få pixels. En højere `imgsz` (1280) finder
  små objekter bedre, men er tydeligt langsommere og bruger mere hukommelse. 640 er hurtigst, men
  finder bolden sjældnere.
- **`FMA_BALL_CONF`:** En lavere værdi giver flere bolddetektioner, men også flere falske.
- **Prøv på et kort klip først** med "Analysér kun de første N sekunder" eller `--max-seconds`.

---

## Hvor gemmes data, og hvordan slettes de?

Alt gemmes lokalt under `FMA_DATA_DIR` (standard `data/` i projektmappen):

```
data/
  videos/<match_id>/<originalt filnavn>.mp4        # original – overskrives aldrig
  processed/<match_id>/run_<run_id>/
      annotated.mp4                                # annoteret video (H.264 hvis ffmpeg findes)
      heatmap_all.png, heatmap_home.png, heatmap_away.png, heatmap_track_<id>.png
      background.jpg                               # videoframe brugt som baggrund i heatmaps
      team_colors.json                             # foreslåede holdfarver
      report.md                                    # rapport
      analysis.log, process_output.log             # log for kørslen
      clips/                                       # eksporterede hændelsesklip
  database/football.db                             # SQLite: kampe, videoer, kørsler, detektioner,
                                                   # tracks, statistik, hændelser, heatmaps, rettelser
  logs/app.log                                     # applikationslog
```

- **Intet sendes til eksterne tjenester.** Videoer, detektioner og resultater forlader ikke
  computeren. Den eneste netværksadgang er, at Ultralytics henter YOLO-vægtene første gang, hvis
  de ikke allerede ligger i `models/`. Streamlits brugsstatistik er slået fra.
- **Sletning:** Siden *Kampe* → fanen *Slet* sletter kampen og alle tilknyttede data i databasen,
  dvs. videoregistreringer, kørsler, detektioner, tracks, statistik, hændelser, heatmaps og
  manuelle rettelser. Den sletter også originalvideoen (`videos/<match_id>/`) og alle
  analyseresultater (`processed/<match_id>/`) på disken. Handlingen kan ikke fortrydes. Af
  sikkerhedshensyn slettes kun filer inden for datamappen.
- Videoer kan vise genkendelige personer. Opbevar og del dem efter de regler, der gælder for dig,
  fx GDPR og klubbens egne regler.
- `data/` og `models/*.pt` er udeladt fra git via `.gitignore`.

---

## Statistik og datakvalitet

### Niveauer

| Niveau | Indhold | Status |
|---|---|---|
| **1** | Det detektoren så i billedet: antal detekterede personer, tracks, bolddetektion, billedpositioner og holdforslag | **Implementeret** |
| 2 | Banerelaterede mål, der kræver homografi og boldtracking, fx positioner på banen, afstande og zoner | Ikke implementeret |
| 3 | Fodboldhændelser og taktik, fx boldbesiddelse og afleveringer | Ikke implementeret |

### Kategorier

Hver måling hører til én af tre kategorier:

- **Observeret data:** direkte optællinger fra detektionerne, fx analyserede frames, maksimalt
  antal personer i ét frame og andel frames med bold.
- **Beregnet statistik:** udledt af de observerede data, fx gennemsnit pr. frame, median synlig
  tid pr. track, track-fragmentering og fordeling i billedets tredjedele.
- **Forsigtige fortolkninger:** korte, regelbaserede sætninger. De laves kun, når de underliggende
  målinger ikke er *utilstrækkelige*, og de beskriver aldrig taktik.

### Målinger (stabile nøgler)

`analysed_frames`, `frames_with_players_pct`, `players_per_frame_mean`/`_median`/`_max`,
`tracks_total`, `tracks_min_duration`, `track_duration_median_s`, `max_simultaneous_tracks`,
`track_fragmentation_ratio`, `ball_detected_pct`, `ball_confidence_mean`,
`team_tracks_<home|away|other|unknown>`, `players_per_frame_mean_<home|away>`,
`position_mean_x_<scope>`, `position_mean_y_<scope>` og `third_<left|middle|right>_pct_<scope>`,
hvor scope er `all`, `home` eller `away`. Fortolkningerne har nøglerne `interp_thirds_<scope>`,
`interp_team_visibility`, `interp_ball_coverage` og `interp_id_switches`.

### Kvalitetsregler

| Kvalitet | Betydning |
|---|---|
| 🟢 **god** | Datagrundlaget opfylder reglerne nedenfor |
| 🟡 **usikker** | Kan bruges med forsigtighed |
| 🔴 **utilstrækkelig** | For lidt data. Værdien vises som *ukendt* og bruges ikke i fortolkninger |

Reglerne er konservative (`src/analytics/statistics.py`):

- Færre end **25 analyserede frames** gør alle målinger højst *usikre*.
- Hvis under **50 %** af frames har mindst én spiller, er alle målinger højst *usikre*.
- Hvis bolden er detekteret i under **20 %** af frames, beregnes boldafhængige gennemsnit ikke
  (*utilstrækkelig*). Selve detektionsandelen rapporteres stadig.
- Holdmålinger kræver mindst **2 tracks pr. hold** (hjemme og ude). Er den gennemsnitlige
  holdsikkerhed under **0,5**, er holdmålingerne højst *usikre*.
- **Track-fragmentering** (tracks pr. maksimalt samtidigt synlige personer) over **3** tyder på
  ID-skift. Track-baserede målinger nedgraderes da til *usikker*.
- **Billedpositioner** er altid højst *usikre*, fordi de er ukalibrerede og kameraet bevæger sig.
  Med færre end **25 positioner** er de *utilstrækkelige*.
- En måling uden værdi er altid *utilstrækkelig*.

### Sådan formuleres resultater forsigtigt

| Sig hellere … | … end |
|---|---|
| "Hjemmeholdets registrerede positioner (i billedet) var oftere i venstre tredjedel (48 %) end i højre (22 %)." | "Hjemmeholdet angreb mest i venstre side." |
| "Der blev i gennemsnit registreret flere spillere fra hjemmeholdet (6,1) end fra udeholdet (4,3) pr. frame." | "Hjemmeholdet havde mest bolden." |
| "Bolden blev kun fundet i 12 % af de analyserede frames; boldbaserede målinger er ikke pålidelige for denne video." | "Bolden var ude af spil 88 % af tiden." |
| "Median synlig tid pr. track var 4,2 s." | "Spillerne spillede i gennemsnit 4,2 s." |

(Tallene er illustrative eksempler på formuleringer.)

Automatiske **hændelser** er kun observationer om datagrundlaget. "Ingen spillere detekteret" kan
skyldes nærbilleder, replays eller reklamer, og "bold ikke synlig" betyder ikke, at bolden var ude
af spil.

---

## Holdidentifikation

Holdtilknytningen er et **forslag** baseret på trøjefarver (`src/detection/team_classifier.py`,
tilpasset fra soccer-vision):

1. For hver spillerboks tages median-farven (Lab) af overkroppen, dvs. ca. 15–50 % af boksens
   højde og de midterste 60 % af bredden. Græs maskeres ud ud fra et lokalt estimat af græssets
   farve, så limegrønne trøjer ikke forsvinder.
2. Farverne samles pr. track (højst 40 prøver pr. track), og trackets farve er medianen.
3. Deterministisk k-means (k=2) på farverne, hvor lysheden vægtes ned for at mindske effekten af
   skygge og sol. Den klynge, der har flest tracks, kaldes **hjemme**. Det er altså tilfældigt,
   hvilket hold der kaldes hjemme.
4. **Andet** (`other`): Tracks langt fra begge holdfarver, typisk dommere, målmænd eller folk ved
   sidelinjen. Hvis der er en tydelig tredje farvegruppe, bliver den også markeret *andet*.
5. **Ukendt** (`unknown`): Er der færre end 4 tracks med farvedata, laves der intet forslag, og
   alle tracks bliver *ukendt*. Tracks uden farvedata bliver også *ukendt*.
6. Hvert track får en sikkerhed mellem 0 og 1 ud fra den relative afstand til de to holdfarver.

**Manuel rettelse:** På siden *Hold* kan du ændre holdet for enkelte tracks eller bytte hjemme og
ude for alle. Ændringerne logges som manuelle rettelser. Tryk derefter **🔄 Genberegn statistik**.
Statistik, heatmaps, datakvalitetshændelser og rapport bliver så genberegnet ud fra de gemte
detektioner, uden at YOLO køres igen. Manuelle og bekræftede hændelser bevares.

Kendte begrænsninger: Ens trøjefarver, stærk skygge, målmandstrøjer og dommere i holdlignende
farver kan give fejl. Kontrollér altid forslaget.

---

## Arkitektur

```
app.py                     Streamlit-indgang (navigation, sidebar)
config.py                  Indstillinger og FMA_*-miljøvariabler
src/
  core/                    Fælles typer (Detection, StatResult …) og fejltyper
  video/                   Metadata, frame-udtræk, annoteret video og klip (OpenCV/ffmpeg)
  detection/               YOLO-detektor, valg af enhed og holdfarve-klassifikation
  tracking/                PlayerTracker (Ultralytics ByteTrack/BoT-SORT)
  analytics/               Statistik (niveau 1), heatmaps og datakvalitetshændelser
  reporting/               Markdown-rapport
  database/                SQLite-skema og repository-funktioner
  pipeline/                Baggrundsproces, analyseforløb, output, genberegning og filhåndtering
  ui/                      De otte Streamlit-sider og fælles hjælpere
  utils/                   Logging og validering
tests/                     pytest
docs/                      ARKITEKTUR.md (modulkontrakter), REPO_EVALUERING.md
models/                    YOLO-vægte (ikke i git)
```

Analysen kører som `python -m src.pipeline.run_analysis --run-id N` i en separat proces. UI'et
blokeres derfor ikke, og analysen fortsætter, selv om siden genindlæses. Status og fremdrift
skrives til databasen.

Detaljer om dataflow, modulkontrakter og databaseskema står i
[`docs/ARKITEKTUR.md`](docs/ARKITEKTUR.md). Evalueringen af eksisterende open source-projekter står
i [`docs/REPO_EVALUERING.md`](docs/REPO_EVALUERING.md).

---

## Test

```bash
pytest -q
```

- De fleste tests kræver **ingen YOLO-vægte** og ingen GPU. De bruger syntetiske data og
  syntetiske videoer. UI'et testes med Streamlits `AppTest`.
- Smoke-testene for detektor og tracker i `tests/test_detection.py` **springes over**, hvis
  vægtene ikke findes. Peg på dem med `FMA_TEST_MODEL` og eventuelt på en testvideo med
  `FMA_TEST_VIDEO`:

  ```bash
  FMA_TEST_MODEL=models/yolo11n.pt FMA_TEST_VIDEO=sti/til/klip.mp4 pytest -q
  ```

- Tests, der kræver ffmpeg, springes over, hvis ffmpeg ikke er installeret.

---

## Fejlfinding

| Problem | Løsning |
|---|---|
| **Modellen kan ikke hentes** (offline, firewall, proxy) | Hent `yolo11n.pt` på en maskine med internet, og læg den i `models/`. Se [`models/README.md`](models/README.md). |
| **Den annoterede video eller et klip kan ikke afspilles i browseren** | Installér ffmpeg (se [Installation](#4-ffmpeg-valgfrit-men-anbefalet)), og kør analysen igen. Uden ffmpeg bruges codec `mp4v`, som mange browsere ikke afspiller. Filen kan stadig åbnes i fx VLC. |
| **"Der kører allerede en analyse for denne kamp."** | Der kan kun køre én analyse pr. kamp ad gangen. Vent, eller stop den under *Upload & analyse* med **⏹️ Stop analyse**. |
| **En analyse står som "I gang" efter et nedbrud eller en genstart** | Genstart appen (`streamlit run app.py`). Ved opstart bliver kørsler, hvis proces ikke længere lever, markeret som *fejlet*. Start derefter en ny analyse. |
| **Ikke nok hukommelse** | Vælg en lavere `imgsz` (fx 640), færre billeder pr. sekund eller "Analysér kun de første N sekunder". Luk andre tunge programmer. |
| **GPU bliver ikke brugt** | Tjek med `python -c "import torch; print(torch.cuda.is_available())"`. Giver det `False`, er CPU-udgaven af PyTorch installeret. Installér torch fra pytorch.org til din CUDA-version (se [GPU](#gpu-valgfrit)). Kolonnen *Enhed* i kørselstabellen viser den valgte enhed. |
| **Videoen er for stor til upload** | Grænsen er 4096 MB. Den sættes både i `.streamlit/config.toml` (`maxUploadSize`) og med `FMA_MAX_UPLOAD_MB`. Ret begge, og hold dem ens. [Kommandolinjen](#kommandolinje) bruger samme grænse (`FMA_MAX_UPLOAD_MB`). Du kan også dele videoen op i kortere filer. |
| **Kun MP4 accepteres** | Konvertér fx med `ffmpeg -i kamp.mov -c:v libx264 -c:a aac kamp.mp4`. |
| **Stier på Windows** (mellemrum, æøå, lange stier) | Sæt stier med mellemrum i anførselstegn. Brug `$env:FMA_DATA_DIR = "D:\Fodbold"` i PowerShell. Får du fejl med meget lange stier, så læg projektet og datamappen tæt på drevroden, fx `C:\pitchvision`, eller slå "long paths" til i Windows. Uploadede filnavne saneres automatisk. |
| **Andre fejl** | Se `data/logs/app.log` og `analysis.log` eller `process_output.log` i kørslens outputmappe. Fejlbeskeden vises også i kørselstabellen. |

---

## Anbefalinger til testdata

- **Start med korte klip på 30–60 s**, før du analyserer en hel kamp. Brug "Analysér kun de
  første N sekunder" eller `--max-seconds`.
- **Test mindst disse fire typer optagelser** (fra projektbriefet):
  1. Fast optagelse med god oversigt over banen.
  2. Optagelse med kamerapanorering.
  3. Video med mange spillere tæt sammen.
  4. Video med dårligere lys eller lavere opløsning.
- **Mål og notér for hver video:**
  - *Detektionsrate:* detekterede personer pr. frame sammenlignet med det, du selv kan tælle i
    nogle stikprøve-frames.
  - *ID-stabilitet:* track-fragmentering og om den samme spiller beholder sit ID i den annoterede
    video.
  - *Boldrate:* `ball_detected_pct`, og om de fundne bolde er rigtige.
  - *Reproducerbarhed:* kør den samme video med de samme indstillinger to gange, og sammenlign
    tallene. Indstillingerne gemmes på hver kørsel.
- **Generalisér aldrig fra én video.** Resultaterne afhænger meget af kamera, opløsning og forhold.

---

## Roadmap

Sprint 1–2 og MVP-delene af Sprint 3–4 (heatmaps, track-varighed, statistikvisning med datakvalitet, tidslinje, klip, manuel bekræftelse og rapport) er implementeret. Følgende er planlagt og **ikke** implementeret endnu:

- **Bedre holdklassifikation**, fx SigLIP-embeddings + PCA + k-means som i `roboflow/sports`
  (MIT) og stemmer pr. track.
- **Fodboldtrænet YOLO-model** (spiller, målmand, dommer, bold), trænet på Roboflow-datasættet
  "football-players-detection" (CC BY 4.0, kræver kreditering). Den skal især forbedre
  bolddetektion og skelne dommere fra spillere.
- **Banekalibrering (homografi)**, så positioner kan angives i banekoordinater (niveau 2).
- **Boldtracking** med interpolation over korte huller.
- **Forslag til fodboldhændelser**, som brugeren bekræfter eller afviser.
- **Boldbesiddelse** med en tydelig "ukendt"-andel, når datagrundlaget ikke rækker.

---

## Licens

PitchVision er licenseret under **GNU Affero General Public License v3.0 (AGPL-3.0)**. Se
[`LICENSE`](LICENSE).

- **Ultralytics YOLO** (kode og `yolo11n.pt`-vægte) er AGPL-3.0.
- **Kode tilpasset fra [AdnaneBJA/soccer-vision](https://github.com/AdnaneBJA/soccer-vision)**
  (AGPL-3.0): holdfarve-klassifikation (græsmaskering, 2-means og stemmer pr. track) og bold-gate.
  Filerne har en kildehenvisning øverst.
- Øvrige afhængigheder og datasæt er listet i [`NOTICE.md`](NOTICE.md).

**Hvad AGPL betyder i praksis:** Du må bruge, ændre og videregive PitchVision. Videregiver du
programmet, skal det ske under AGPL-3.0 med kildekode. Stiller du PitchVision til rådighed for
andre over et netværk, fx som en hostet Streamlit-app, skal brugerne kunne få den komplette
kildekode, **inklusive dine ændringer**. Ren lokal brug på din egen computer udløser ikke
forpligtelser over for andre. Det er ikke juridisk rådgivning, og ved kommerciel brug bør du læse
licensen selv.
