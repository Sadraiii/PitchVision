# Evaluering af eksisterende repositories til PitchVision

Dato: 12. december 2026. Hvert repo er gennemgået på kildekodeniveau af en separat analyse
(kode, arkitektur, dependencies, licens, modeller, tracking og analytics). Koden blev ikke kørt.
Stjerner/aktivitet kunne ikke hentes; alle fem repos har kun ét synligt commit.

## Sammenligning

| | shehfin/ai-football-analyst | governedchaos/soccer-film-analysis | AdnaneBJA/soccer-vision | SaadBrohi/Football-Match-Analysis | budun-ov/football-analytics |
|---|---|---|---|---|---|
| **Licens (kode)** | Ingen (alle rettigheder forbeholdt) | Ingen LICENSE-fil (README påstår MIT) | AGPL-3.0 | MIT | AGPL-3.0 |
| **Må kode genbruges?** | Nej | Nej (før forfatter tilføjer licens) | Ja, hvis PitchVision er AGPL-3.0 | Ja (med copyright-notits) | Ja, hvis PitchVision er AGPL-3.0 |
| **Størrelse** | ~1k linjer | ~29k linjer | ~2k linjer | ~0,5k linjer | ~3,5k linjer |
| **Tests** | Kun manuelle scripts | ~180 pytest | 5 unittest-filer + CI (Ubuntu/Windows) | Ingen | Ingen |
| **Detektion** | COCO YOLOv8n (person/bold) | COCO YOLOv8 | Fodbold-YOLOv8x (spiller/målmand/dommer/bold) | Egen YOLOv5m (4 klasser), ubenchmarket | Egen YOLOv8 (4 klasser), vægte på HF |
| **Tracking** | Ultralytics ByteTrack | supervision ByteTrack + ID-stabilisering | ByteTrack pr. klasse + bold-gate | supervision ByteTrack | supervision ByteTrack |
| **Holdtildeling** | Ingen | K-means på trøjefarve (Lab) | Lab-farve, græs maskeret, 2-means, stemmer pr. track, "ukendt" | K-means fra frame 0 kun | SigLIP + PCA + K-means, stemmer pr. track |
| **Banekoordinater** | Nej | Klasse findes, bruges ikke | Manuel 4-punkts homografi (fast kamera) | Nej | TVCalib pr. frame (GPU-tungt, kun 1080p) |
| **Statistik** | Afstand/fart i pixels, heatmaps, heuristiske afleveringer/skud | Mange (xG, PPDA, formationer), men flere er tomme eller i pixels | Besiddelse med "ukendt", pixel-distance, heatmaps, boldsynlighed | **Besiddelse genereres med `random`** | Besiddelse (fejl i frame-alignment), fart |
| **Database / historik** | Nej | SQLAlchemy (Game/Player/Tracking/Event) | Nej (CSV/JSON) | Nej | Nej (pickle-cache) |
| **UI** | Streamlit (simpel) | PyQt6 desktop | Statisk HTML-rapport | Ingen | Konsol |
| **Ærlighed om usikkerhed** | God | Svag (50/50 ved manglende data) | Meget god | Opdigtede tal | God i README |
| **Egnethed som fundament** | 1/5 | 1,5/5 | **3/5** | 1/5 | 2/5 |

## Hovedkonklusioner

1. **Ingen af de fem er egnede at forke som fundament.** De mangler database, historik og
   sammenligning på tværs af kampe, og flere har brudte eller opdigtede statistikker.
2. **soccer-vision er den bedste kodebase.** Den er ren, testet og ærlig om usikkerhed. Den er
   AGPL-3.0, så koden kan kun genbruges direkte, hvis PitchVision selv bliver AGPL-3.0.
3. **Licens skal afgøres én gang for hele projektet.** Ultralytics YOLO (kode og vægte) er selv
   AGPL-3.0. Bruger PitchVision Ultralytics, gælder AGPL-forpligtelserne allerede (inkl. kildekode
   til brugere af en netværkstjeneste), medmindre der købes en Ultralytics Enterprise-licens.
4. **De bedste "afprøvede" byggesten er ikke de fem repos, men bibliotekerne bag dem:**
   - `supervision` (Roboflow, MIT, v0.33): ByteTrack, annotatorer, video-utilities, zoner.
   - `roboflow/sports` (MIT): banekeypoints, homografi (ViewTransformer), SigLIP-holdklassifikation,
     radar-visning. Det er den kode, budun-ov og soccer-vision er inspireret af.
   - Roboflow-datasættet "football-players-detection" (CC BY 4.0, kræver kreditering) til at træne
     en fodboldspecifik model (spiller/målmand/dommer/bold).

## Hvad kan genbruges lovligt

| Komponent | Kilde | Licens | Anbefaling |
|---|---|---|---|
| ByteTrack, annotatorer | supervision | MIT | Brug som dependency |
| Homografi, banekeypoints, SigLIP-holdklassifikation | roboflow/sports | MIT | Brug/tilpas med notits |
| Fodbolddatasæt (4 klasser) | Roboflow Universe | CC BY 4.0 | Brug med kreditering |
| Holdfarve-klassifikation, bold-gate, scene-cut-detektor, "observed-only" analytics, evaluering | soccer-vision | AGPL-3.0 | Direkte genbrug kun hvis PitchVision er AGPL; ellers kun idéer |
| Fart med median + Savitzky–Golay og "kun fart når kalibreret" | budun-ov | AGPL-3.0 | Idé (genimplementeres) |
| Databaseskema Game/Team/Player/Tracking/Event med pixel- og banekoordinater, sammenligning af kampe | soccer-film-analysis | Ingen licens | Kun idé |
| Boldinterpolation med maks. hul, afvisning af urealistiske spring | shehfin, SaadBrohi | Ingen / MIT | Idé |
| Tilfældig besiddelse, pickle-stubs | SaadBrohi | MIT | **Må ikke bruges** |

## Anbefalet fundament for PitchVision

Byg PitchVision på egen modulær arkitektur (se `ARKITEKTUR.md`) oven på afprøvede biblioteker:
**Ultralytics YOLO** (detektion) + **supervision** (ByteTrack, annotering) + **roboflow/sports**
(homografi og holdklassifikation i senere sprints) + **SQLite/SQLAlchemy-agtig datamodel** til
historik og sammenligning + **Streamlit**. Tag designidéerne fra soccer-vision (ærlige "ukendt"-
værdier, stemmer pr. track, evaluering), og genbrug dens kode direkte, hvis projektet licenseres
AGPL-3.0.

Til første MVP bruges COCO-vægte (`yolo11n.pt`, ingen træning nødvendig). En fodboldtrænet model
(spiller/målmand/dommer/bold) trænes på CC BY 4.0-datasættet i en senere sprint og forbedrer især
bolddetektion og dommerskelnen.
