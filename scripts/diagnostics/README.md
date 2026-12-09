# Scripts de diagnostic ponctuels

Ces scripts ont servi à calibrer des seuils ou à investiguer un bug
précis pendant le développement. Ils ne font pas partie du pipeline
applicatif (ingestion, RAG, UI) et ne sont pas couverts par la suite de
tests -- gardés pour leur traçabilité (comment un seuil a été obtenu),
pas pour être relancés en routine.

- `calibrate_image_threshold.py` -- calibration de
  `IMAGE_MIN_SCORE`/`IMAGE_REVIEW_SCORE` (`app/config.py`) sur les
  fixtures `docs/diagnostics/image_threshold/`.
- `diagnose_page5.py` -- investigation ponctuelle d'une confusion
  page/pictogramme observée sur la question « atmosphère explosive »
  (p. 5), voir `docs/known_issues.md`.
- `profile_image_search.py` -- profilage du coût CUDA/modèle d'un appel
  de recherche par image (`python -m scripts.diagnostics.profile_image_search
  [image_path]`).
