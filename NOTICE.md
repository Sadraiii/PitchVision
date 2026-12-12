# Tredjepartskode og licenser

PitchVision er licenseret under **GNU AGPL-3.0** (se `LICENSE`).

| Komponent | Licens | Brug |
|---|---|---|
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (kode og `yolo11n.pt`-vægte) | AGPL-3.0 | Detektion og ByteTrack/BoT-SORT-tracking |
| [AdnaneBJA/soccer-vision](https://github.com/AdnaneBJA/soccer-vision) | AGPL-3.0 | Holdfarve-klassifikation (græsmaskering, 2-means, stemmer pr. track) og bold-gate er tilpasset herfra. Filer med tilpasset kode har en kildehenvisning øverst. |
| OpenCV, NumPy, pandas, Matplotlib, Streamlit, PyTorch | Apache-2.0 / BSD | Video, beregning, UI |
| COCO-datasættet (bag `yolo11n.pt`) | CC BY 4.0 (annotationer) | Fortrænet model |

AGPL-3.0 betyder bl.a., at hvis du stiller PitchVision til rådighed for andre over et netværk
(fx en hostet Streamlit-app), skal brugerne kunne få kildekoden, inklusive dine ændringer.
