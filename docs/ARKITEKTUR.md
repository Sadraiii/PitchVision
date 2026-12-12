# Teknisk plan og modulkontrakter (Sprint 1 + 2 + MVP)

Dette dokument er den bindende kontrakt mellem modulerne. Fælles typer ligger i
`src/core/types.py`, fejltyper i `src/core/errors.py` og konfiguration i `config.py`.
Alle moduler importeres med absolutte imports fra projektroden (fx
`from src.core.types import Detection`, `from config import load_settings`).
Python >= 3.11, type hints og docstrings på offentlige funktioner.

## Overblik over dataflow

```
Streamlit (app.py, src/ui/*)
   │ opret kamp / upload  ──► src/database (SQLite)  ◄── status/progress ──┐
   │ "Start analyse"  ──► starter subprocess: python -m src.pipeline.run_analysis --match-id N
   ▼                                                                         │
src/pipeline/analysis_runner.py                                              │
   1. src/video/video_loader.read_metadata()                                 │
   2. src/video/frame_extractor.iter_frames(sample_fps)                      │
   3. src/tracking/player_tracker.PlayerTracker.update(frame) -> [Detection] │
   4. src/detection/team_classifier: farveudtræk pr. track + k-means         │
   5. src/video/clip_exporter.AnnotatedVideoWriter (annoteret MP4)           │
   6. src/analytics: heatmaps, statistik (niveau 1), datakvalitetshændelser  │
   7. src/reporting/report_generator: Markdown-rapport                       │
   8. gem alt i DB + filer i processed/<match_id>/run_<run_id>/ ─────────────┘
```

Analysen kører i en separat proces, så UI'et aldrig blokeres, og den overlever
Streamlit-reruns. Progress og status skrives til tabellen `analysis_runs`.

## Vigtige beslutninger

* **Licens:** Projektet er AGPL-3.0 (brugerens valg). Kode fra AdnaneBJA/soccer-vision (AGPL-3.0)
  må genbruges/tilpasses; sæt da en kildehenvisning øverst i filen:
  `# Dele tilpasset fra AdnaneBJA/soccer-vision (AGPL-3.0): <fil>`. Lokal kopi:
  `/home/claude/research/adnanebja/soccer-vision/src/soccer_vision/`.

* **Model:** Ultralytics `yolo11n.pt` (COCO): klasse 0 `person` → `player`,
  klasse 32 `sports ball` → `ball`. COCO kan ikke skelne dommere fra spillere;
  dommere/målmænd fanges i stedet som farve-outliers (`TEAM_OTHER`) i
  holdklassifikationen og markeres til manuel kontrol. Licens: AGPL-3.0.
* **Tracking:** Ultralytics' indbyggede ByteTrack (`model.track(persist=True,
  tracker="bytetrack.yaml")`). BoT-SORT kan vælges via `FMA_TRACKER`.
* **Device:** `auto` → `cuda` hvis tilgængelig, ellers `mps`, ellers `cpu`.
* **Koordinater:** Alle positioner er *billedkoordinater* (pixels / normaliseret
  0–1). Der er ingen homografi til banekoordinater i MVP. Det skal stå i UI og rapport.
* **Ingen opfundne tal:** Statistikker returneres som `StatResult` med metode og
  kvalitet. Kan noget ikke beregnes, er `value=None` og `quality=INSUFFICIENT`.

## Filstruktur for output

```
data/
  videos/<match_id>/<original filnavn>.mp4          # original – overskrives aldrig
  processed/<match_id>/run_<run_id>/
      annotated.mp4                                 # H.264 hvis ffmpeg findes
      heatmap_all.png, heatmap_home.png, heatmap_away.png, heatmap_track_<id>.png
      report.md
      analysis.log
  database/football.db
  logs/app.log
```

## Modulkontrakter

### src/utils
* `logging_config.setup_logging(log_dir: Path, level=logging.INFO, log_file="app.log") -> logging.Logger`
  (rotating file + console, idempotent).
* `validators.ALLOWED_EXTENSIONS`, `validate_upload_filename(name: str, allowed=(".mp4",)) -> str`
  (returnerer sikkert filnavn, rejser `VideoValidationError`),
  `validate_file_size(size_bytes: int, max_mb: int) -> None`,
  `validate_match_input(home_team: str, away_team: str, match_date: date|str|None) -> list[str]`
  (liste af danske fejlbeskeder, tom = ok), `sanitize_filename(name: str) -> str`.

### src/video
* `video_loader.read_metadata(path: str|Path) -> VideoMetadata` – rejser
  `VideoValidationError` ved manglende fil, ulæselig fil, 0 frames, fps<=0.
  Hvis `CAP_PROP_FRAME_COUNT` er upålidelig (<=0), tælles frames manuelt.
* `video_loader.validate_video(path, allowed_extensions, max_size_mb) -> VideoMetadata`
  (endelse + størrelse + kan åbnes + kan læse første frame).
* `frame_extractor.compute_frame_step(video_fps: float, sample_fps: float|None) -> int` (>=1; None → 1).
* `frame_extractor.iter_frames(path, sample_fps: float|None = None, start_s: float = 0.0,
  end_s: float|None = None, max_frames: int|None = None) -> Iterator[FrameSample]`
  – springer korrupte frames over (logger dem), stopper ved EOF.
* `frame_extractor.count_sampled_frames(meta: VideoMetadata, sample_fps) -> int` (til progress).
* `clip_exporter.draw_detections(image, detections: list[Detection],
  track_colors: dict[int, tuple[int,int,int]] | None = None, show_conf: bool = True) -> np.ndarray`
  (kopi; spillere: boks + "#id conf"; bold: cirkel).
* `clip_exporter.AnnotatedVideoWriter(path: Path, fps: float, frame_size: tuple[int,int])` –
  `.write(image)`, `.close() -> Path` (skriver mp4v via OpenCV, og transkoder til H.264 med
  ffmpeg hvis tilgængelig, så videoen kan afspilles i browseren); context manager.
* `clip_exporter.export_clip(src: Path, dst: Path, start_s: float, end_s: float) -> Path`
  (ffmpeg hvis tilgængelig, ellers OpenCV).
* `clip_exporter.ffmpeg_available() -> bool`.

### src/detection + src/tracking
* `detection/yolo_detector.select_device(preference: str = "auto") -> str`.
* `detection/yolo_detector.YoloDetector(model_path: str, device: str = "auto", conf=0.25,
  ball_conf=0.15, iou=0.5, imgsz=960)` – `.detect(frame: FrameSample) -> list[Detection]`
  (uden track_id). Mapper COCO-klasser via `COCO_CLASS_MAP = {0: "player", 32: "ball"}`;
  ignorerer andre klasser. Rejser `ModelLoadError` med forståelig besked.
  Eksponér også `load_yolo_model(model_path, device)` som både detektor og tracker bruger.
* `tracking/player_tracker.PlayerTracker(model_path, device="auto", conf=0.25, ball_conf=0.15,
  iou=0.5, imgsz=960, tracker="bytetrack.yaml")` – `.update(frame: FrameSample) -> list[Detection]`
  (spillere med track_id; bold med track_id=None – bolden trackes ikke i MVP, kun detekteres),
  `.reset()`. Brug `model.track(..., persist=True, classes=[0, 32], conf=min(conf, ball_conf))`
  og filtrer derefter spillere med `conf` og bold med `ball_conf`.
  Hvis kun én bold pr. frame er fysisk mulig: behold kun den med højest confidence.
* `detection/team_classifier.extract_jersey_color(image, bbox: tuple[float,float,float,float])
  -> np.ndarray | None` – median-farve (Lab, float32 shape (3,)) af overkroppen
  (ca. 15–50 % af boksens højde, midterste 60 % af bredden), hvor grønne (græs) pixels maskeres ud
  via HSV. None hvis for få pixels.
* `detection/team_classifier.TeamColorAccumulator` – `.add(track_id: int, color: np.ndarray)`,
  `.track_colors(min_samples: int = 3) -> dict[int, np.ndarray]` (median pr. track).
* `detection/team_classifier.classify_teams(track_colors: dict[int, np.ndarray],
  outlier_factor: float = 2.5) -> TeamAssignment` – k-means k=2 (cv2.kmeans eller numpy, fast seed,
  deterministisk). Klynge med flest tracks → `TEAM_HOME` (det er kun et *forslag*; brugeren kan bytte).
  Tracks langt fra begge centroider → `TEAM_OTHER`. < 4 tracks → alle `TEAM_UNKNOWN` med note.
  Confidence ud fra relativ afstand til de to centroider. `team_colors_bgr` konverteres tilbage til BGR.

### src/analytics
Input-DataFrame `detections_df` har kolonnerne:
`frame_index, timestamp_s, class_name, confidence, x1, y1, x2, y2, track_id` (track_id kan være NaN).
`tracks_df`: `track_id, first_s, last_s, n_detections, team, team_confidence`.

* `heatmaps.positions_from_detections(detections_df, width, height, team_by_track: dict[int,str]|None=None,
  team: str|None=None, track_id: int|None=None) -> np.ndarray` (N,2), normaliseret 0–1, fodpunkt
  (bundmidt af boks), kun `class_name == "player"`.
* `heatmaps.compute_heatmap(points: np.ndarray, bins=(64,40), sigma: float = 1.5) -> np.ndarray`
  (shape (bins_y, bins_x), normaliseret så sum=1; nuller hvis ingen punkter; gaussisk udglatning
  med cv2.GaussianBlur).
* `heatmaps.render_heatmap(heat: np.ndarray, out_path: Path, background_bgr: np.ndarray|None = None,
  title: str = "") -> Path` – PNG via matplotlib (Agg backend), valgfri baggrund (fx et videoframe),
  tekst "Billedkoordinater – ikke kalibreret til banen".
* `statistics.compute_level1_statistics(detections_df, tracks_df, video_meta: VideoMetadata,
  sample_fps: float, min_track_seconds: float = 1.0) -> list[StatResult]`. Mindst:
  - analyserede frames, andel frames med ≥1 spiller, gennemsnit/median/max antal detekterede spillere pr. frame
  - gennemsnitligt antal detekterede spillere pr. hold pr. frame (hvis holdtildeling findes)
  - antal tracks i alt og antal tracks ≥ min_track_seconds, median track-varighed (synlig tid, IKKE spilletid)
  - track-fragmentering: tracks pr. maksimalt samtidigt synlige spillere (indikator for ID-skift)
  - andel frames hvor bolden er detekteret, gennemsnitlig boldconfidence
  - gennemsnitlig billedposition (x,y normaliseret) pr. hold og andel i venstre/midte/højre tredjedel af billedet
  Kvalitet: fx boldandel < 20 % → `INSUFFICIENT` for boldbaserede målinger; vær konservativ.
* `statistics.track_summary(detections_df) -> pd.DataFrame` (track_id, first_s, last_s, duration_s,
  n_detections, mean_conf).
* `statistics.timeseries_players_per_team(detections_df, team_by_track) -> pd.DataFrame`
  (timestamp_s, team, n_players) til grafer.
* `event_detection.detect_data_quality_events(detections_df, sample_fps: float, video_duration_s: float,
  min_gap_s: float = 3.0) -> list[EventSuggestion]` – sammenhængende perioder uden spillere
  (`datakvalitet_ingen_spillere`) og uden bold (`bold_ikke_synlig`), status AUTO. Disse er
  observationer om datagrundlaget, ikke fodboldhændelser.
* `event_detection.EVENT_TYPES` – dict maskinnavn → dansk label, inkl. manuelle typer
  (`skud`, `maal`, `hjoernespark`, `frispark`, `indkast`, `afleveringer`, `boldtab`, `andet`).

### src/reporting
* `report_generator.generate_report(match: dict, video_meta: VideoMetadata, stats: list[StatResult],
  events: list[dict], heatmap_paths: dict[str, Path], team_names: dict[str,str]) -> str` (Markdown, dansk).
  Sektioner: Kampoversigt, Datakvalitet, Observeret data, Beregnet statistik, Forsigtige
  fortolkninger (kun regelbaserede, fx "registrerede positioner var oftere i venstre tredjedel",
  og kun hvis kvalitet ≠ INSUFFICIENT), Hændelser (bekræftede vs. afventende), Begrænsninger.
  `events` er rækker fra events-tabellen (dicts).

### src/database
`db.py`: `get_connection(db_path: Path) -> sqlite3.Connection` (row_factory=sqlite3.Row,
foreign_keys=ON, WAL), `init_db(db_path: Path) -> None` (idempotent, `CREATE TABLE IF NOT EXISTS`),
`SCHEMA_VERSION`. Kun standard-SQL så PostgreSQL kan indføres senere.

Tabeller:
* `matches(id PK, home_team, away_team, match_date TEXT, competition, duration_min REAL, notes,
  created_at, updated_at)`
* `videos(id PK, match_id FK→matches ON DELETE CASCADE, file_path, original_filename, width, height, fps,
  frame_count, duration_s, codec, file_size_bytes, uploaded_at)`
* `analysis_runs(id PK, match_id FK, video_id FK, status TEXT (AnalysisStatus-værdier), progress REAL 0–1,
  message TEXT, error TEXT, settings_json TEXT, output_dir TEXT, annotated_video_path TEXT,
  report_path TEXT, pid INTEGER, started_at, finished_at)`
* `detections(id PK, run_id FK ON DELETE CASCADE, frame_index, timestamp_s, class_name, confidence,
  x1, y1, x2, y2, track_id NULL)` + index på (run_id, frame_index) og (run_id, track_id)
* `tracks(id PK, run_id FK, track_id, first_s, last_s, n_detections, mean_conf, team, team_confidence,
  team_source TEXT ('auto'|'manuel'))`, UNIQUE(run_id, track_id)
* `events(id PK, match_id FK, run_id FK NULL, event_type, start_s, end_s, team NULL, track_id NULL,
  confidence NULL, method, validation_status, description, created_at, updated_at)`
* `statistics(id PK, run_id FK, key, label, value_num REAL NULL, value_text TEXT NULL, unit, level,
  category, method, quality, note, team NULL, period)`
* `manual_corrections(id PK, match_id FK, run_id NULL, entity_type ('track'|'event'|'match'),
  entity_id, field, old_value, new_value, created_at)`
* `heatmaps(id PK, run_id FK, scope ('all'|'team'|'track'), scope_value NULL, file_path)`

`repositories.py` – funktioner der tager `conn` som første argument og returnerer `dict`/lister af
dicts (eller DataFrames hvor angivet):
* Matches: `create_match(conn, home_team, away_team, match_date, competition=None, duration_min=None,
  notes=None) -> int`, `get_match(conn, match_id) -> dict|None`, `list_matches(conn) -> list[dict]`
  (inkl. seneste run-status), `update_match(conn, match_id, **fields) -> None`,
  `delete_match(conn, match_id) -> list[str]` (sletter rækker via cascade og returnerer filstier/mapper,
  som kalderen skal slette fra disk).
* Videos: `add_video(conn, match_id, file_path, original_filename, meta: VideoMetadata) -> int`,
  `get_video_for_match(conn, match_id) -> dict|None` (seneste).
* Runs: `create_run(conn, match_id, video_id, settings: dict) -> int`,
  `update_run(conn, run_id, **fields)`, `get_run(conn, run_id)`, `get_latest_run(conn, match_id)`,
  `list_runs(conn, match_id)`, `get_latest_finished_run(conn, match_id)`.
* Detections: `insert_detections(conn, run_id, detections: Iterable[Detection]) -> int` (executemany,
  batch), `get_detections_df(conn, run_id) -> pd.DataFrame` (kolonner som i analytics).
* Tracks: `upsert_tracks(conn, run_id, rows: list[dict])`, `get_tracks_df(conn, run_id) -> pd.DataFrame`,
  `set_track_team(conn, run_id, track_id, team, match_id) -> None` (team_source='manuel' + log i
  manual_corrections).
* Events: `add_event(conn, match_id, event: EventSuggestion, run_id=None) -> int`,
  `list_events(conn, match_id, include_rejected=True) -> list[dict]`,
  `update_event(conn, event_id, match_id, **fields)` (log ændringer i manual_corrections),
  `delete_event(conn, event_id)`, `delete_auto_events_for_run(conn, run_id)`.
* Statistics: `replace_statistics(conn, run_id, stats: list[StatResult])`,
  `get_statistics(conn, run_id) -> list[dict]`.
* Heatmaps: `add_heatmap(conn, run_id, scope, scope_value, file_path)`, `list_heatmaps(conn, run_id)`.
* Corrections: `list_corrections(conn, match_id) -> list[dict]`.

### src/pipeline (lead)
* `analysis_runner.run_analysis(run_id: int, settings: Settings, cancel_check: Callable[[], bool]|None=None) -> None`
* `run_analysis.py` – CLI: `python -m src.pipeline.run_analysis --run-id N` (og `--video PATH`
  for kørsel uden UI/database i testøjemed).
* `launcher.start_analysis_process(match_id, settings) -> int` (opretter run, starter subprocess, returnerer run_id).
* `recompute.recompute_after_corrections(run_id, settings) -> None` – genberegner statistik, heatmaps
  og rapport ud fra gemte detektioner + manuelle holdrettelser (uden at køre YOLO igen).

### src/ui + app.py
Streamlit multipage via `st.navigation` eller faner. Sider: Kampoversigt (opret/rediger/slet),
Upload og analyse (upload, metadata, start analyse, progress med auto-refresh, fejl),
Video (original + annoteret video), Hold (holdfarver, track-liste, ret holdtilknytning),
Statistik (tabel med kvalitet/metode, grafer), Heatmaps, Hændelser (tidslinje, opret/bekræft/afvis,
klipafspilning), Rapport (vis + download Markdown). Alle tekster på dansk.
