# data/ — contenu non versionné

Ce dossier contient des données générées ou spécifiques à une machine :
rien ici n'est commité à l'exception de ce README et de
`data/pdf/README.md` (voir `.gitignore`).

## Le manuel PDF n'est pas dans le dépôt

Le PDF utilisé pour la démonstration (notice Lowara, manuel de
maintenance) **n'est pas inclus dans le dépôt Git** : il appartient au
constructeur (droits d'auteur), pas au projet. Deux façons de reproduire
le projet sans ce fichier précis :

1. **Fournir votre propre PDF** : déposez un PDF technique de maintenance
   (texte + images + tableaux, 20 à 80 pages) dans `data/pdf/document.pdf`
   -- voir `data/pdf/README.md` pour les critères et
   `python -m scripts.inspect_pdf` pour vérifier qu'il convient. Puis
   indexez-le : `python -m app.ingestion data/pdf/document.pdf`.

2. **Importer un index déjà construit** (recommandé pour reproduire les
   résultats de ce projet sans refaire l'extraction/les embeddings/les
   descriptions VLM) : récupérez un export produit par
   `scripts/export_index.py` (zip contenant le dump PostgreSQL + les
   dossiers `data/processed/`/`data/media/`, jamais le PDF lui-même ni ses
   images extraites commitées sur GitHub) et importez-le avec
   `python -m scripts.import_index <export>.zip`. Voir
   [docs/setup.md](../docs/setup.md) et le flux « collègue » dans le
   [README](../README.md) pour la procédure complète (native ou Docker).

## Sous-dossiers

- `pdf/` -- le PDF source (voir `pdf/README.md`).
- `media/` -- images extraites du PDF (régénérées par l'ingestion, jamais
  commitées).
- `processed/` -- nœuds extraits (`nodes.jsonl`) et manifeste
  d'indexation par document (`<sha256[:12]>/manifest.json`), régénérables.
- `test_photos/` -- photos utilisées pour tester la recherche par image
  pendant le développement (gitignored, pas requis pour faire tourner
  l'app).
