# YOLO-modeller

Mappen indeholder YOLO-vægte (`.pt`-filer). PitchVision finder modeller her, medmindre du har
angivet en anden mappe med `FMA_MODELS_DIR`.

## Standardmodel

| | |
|---|---|
| **Fil** | `yolo11n.pt` (Ultralytics YOLO11 nano) |
| **Trænet på** | COCO (80 klasser) |
| **Klasser som PitchVision bruger** | `0` = `person` → *player*, `32` = `sports ball` → *ball*. Alle andre klasser ignoreres. |
| **Licens** | AGPL-3.0 (Ultralytics). Se `NOTICE.md` og `LICENSE` i projektroden. |

COCO-modellen skelner ikke mellem spillere, målmænd, dommere og tilskuere. Alle bliver
detekteret som *person*. Bolden er lille og bliver ofte ikke fundet, især i vidvinkel.

## Automatisk download

Ligger `yolo11n.pt` ikke i denne mappe, henter Ultralytics filen automatisk første gang en
analyse kører. Det kræver internetadgang én gang. Det er den eneste netværksadgang i
PitchVision.

**Offline eller bag firewall:** Hent `yolo11n.pt` fra Ultralytics på en maskine med internet, og
kopiér filen hertil:

```
models/
  yolo11n.pt
```

## Brug af en anden model

Vælg modellen med miljøvariablen `FMA_MODEL`. Værdien er et filnavn i denne mappe (eller i
`FMA_MODELS_DIR`) eller et officielt modelnavn, som Ultralytics kan hente:

```bash
# macOS / Linux – større COCO-model: bedre nøjagtighed, men langsommere
FMA_MODEL=yolo11s.pt streamlit run app.py
```

```powershell
# Windows PowerShell
$env:FMA_MODEL = "yolo11s.pt"; streamlit run app.py
```

Modelnavnet gemmes på hver analysekørsel, så du kan se, hvilken model et resultat kommer fra.

| Model | Hvornår |
|---|---|
| `yolo11n.pt` (standard) | Hurtigst. God til CPU. |
| `yolo11s.pt` / `yolo11m.pt` | Bedre nøjagtighed, især for små objekter. Tydeligt langsommere på CPU. |
| Egen fodboldtrænet model | Se nedenfor. |

### Egen (fodboldtrænet) model

En model, der er trænet på fodbolddata (fx spiller, målmand, dommer, bold), kan give bedre
bolddetektion. Bemærk dog:

> **Klassemappingen forudsætter i dag COCO-id'er.** `COCO_CLASS_MAP = {0: "player", 32: "ball"}`
> i `src/detection/yolo_detector.py` afgør, hvilke klasse-id'er der læses som spiller og bold.
> Trackeren (`src/tracking/player_tracker.py`) bruger også id 0 og 32. En model med andre
> klasse-id'er, fx `0=ball, 1=goalkeeper, 2=player, 3=referee`, kræver derfor, at mappingen
> tilpasses i koden. Ellers bliver dens detektioner ignoreret eller fejlklassificeret.

Husk også at overholde licensen for datasættet og vægtene. Roboflow-datasættet
"football-players-detection" er fx CC BY 4.0 og kræver kreditering.

## Git

`.pt`-filer er udeladt fra git (`models/*.pt` i `.gitignore`). Modelvægte skal derfor hentes eller
kopieres separat på hver maskine.
