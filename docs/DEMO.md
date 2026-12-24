# Script de démonstration — MaintiDoc (Partie I)

Durée cible : 7 à 10 minutes. Ordre exact des clics/questions, réponse
attendue (issue d'une exécution réelle), et ce qu'il faut dire au
professeur. Tous les chiffres sont des résultats observés sur cette
machine, pas des garanties.

## Avant la démo (checklist)

1. **Ne pas toucher aux autres projets Docker** de la machine (ne pas les
   arrêter, ne pas les modifier).
2. Démarrer Docker Desktop si l'app tourne en conteneur, sinon lancer
   l'app native (`python -m streamlit run ui/streamlit_app.py`).
3. S'assurer qu'Ollama tourne (`ollama serve` ou déjà démarré) et que le
   modèle `qwen2.5:7b-instruct-q3_K_M` est présent (`ollama list`).
4. Fermer les autres applications gourmandes en GPU (jeux, autre
   inférence) pour éviter un partage de VRAM (GPU 6 Go).
5. Lancer `python -m scripts.demo_warmup` 1 à 2 minutes avant la démo
   (charge BGE-M3/MobileCLIP/LLM et pose une question test) — la première
   question posée en direct sera alors rapide.

## Plan B (si quelque chose échoue en direct)

- Si le GPU/Ollama est indisponible : repasser en mode **Simple** plutôt
  qu'Agent (plus rapide, moins de dépendance au modèle).
- Si Docker est indisponible : utiliser l'app **native** (déjà testée,
  voir `docs/setup.md`).
- Garder les captures `docs/design/screenshots/` ouvertes dans un onglet à
  part, pour montrer le résultat même si une requête live est trop lente.

## Déroulé

### 1. Upload du PDF dans Streamlit (~1 min)

- Aller sur la page **Document**.
- Cliquer **« Importer un autre PDF »**, sélectionner un PDF (même déjà
  indexé : le flux reste visible).
- **Dire** : « Le PDF est analysé via LlamaIndex -- un `BaseReader`
  personnalisé qui s'appuie sur PyMuPDF pour le texte, les tableaux et les
  images, puis indexé en embeddings (BGE-M3 pour le texte, MobileCLIP pour
  les images) dans PostgreSQL/pgvector. »

### 2. Question en mode Agent, avec sa trace (~2 min)

- Basculer le sélecteur de mode sur **Agent**.
- Poser : *« Que faut-il faire si le dispositif de protection à courant
  différentiel résiduel (RCD) s'est déclenché et que l'unité ne s'allume
  pas ? »*
- **Réponse attendue** (observée) : une procédure en plusieurs étapes
  citant `[p. 35, tableau]`, en ~27 s, avec 1 recherche d'outil visible
  dans « Raisonnement de l'agent · 1 recherche(s) ».
- **Dire** : « L'agent LangChain décide lui-même quel outil interroger
  (texte, tableaux, figures) avant de répondre -- c'est l'architecture
  principale demandée par le sujet : Streamlit → agent LangChain → outils
  + recherche vectorielle PGVector → LLM. »

### 3. Question en mode Simple, puces de citation + « Voir le passage » (~1,5 min)

- Repasser en mode **Simple**.
- Poser : *« Quelle classe de résistance à la compression le béton
  doit-il avoir ? »*
- **Réponse attendue** : *« Le béton doit avoir une classe de résistance à
  la compression de C12/15 [p. 20]. »* en ~17 s, avec une puce de
  citation cliquable `p. 20`.
- Cliquer **« Voir le passage »** pour montrer le texte source reformaté.
- **Dire** : « Le mode Simple est le chemin rapide/vérifié -- une seule
  recherche hybride (vecteur + texte intégral français) puis une
  génération, avec vérification automatique des citations et des
  nombres cités. »

### 4. Question pictogramme, avec le tableau complet (~1,5 min)

- Poser : *« Quel pictogramme de sécurité signale un risque d'atmosphère
  explosive ? »*
- **Réponse attendue** : description du pictogramme « EX » citant
  `[p. 5, tableau]`, en ~3 s.
- Ouvrir la source pour montrer le tableau complet des pictogrammes.
- **Dire** : « Les tableaux sont extraits cellule par cellule (grille
  PyMuPDF), pas juste en texte brut -- important pour les manuels
  techniques qui mélangent prose et tableaux de pictogrammes. »

### 5. Recherche par image, acceptée puis rejetée (~1,5 min)

- Page **Recherche par image**.
- Uploader `data/test_photos/images.jpg` (photo de pompe Lowara).
- **Résultat attendu** : correspondance confiante, page 1, score ≈ 0,860.
- Uploader une photo clairement non liée (ex.
  `data/test_photos/2021-article-pompes-lowara-serie-scuba.jpg`).
- **Résultat attendu** : rejet, score ≈ 0,477 (sous le seuil 0,64).
- **Dire** : « Les seuils (0,64 / 0,76) sont calibrés sur un jeu de 51
  images de figures perturbées + 66 images hors domaine, jamais devinés --
  voir `app/config.py` et `docs/NOTE_TECHNIQUE.md` §7. »

### 6. Page Document, métriques (~1 min)

- Revenir sur **Document** : montrer le nombre de passages/tableaux/
  figures indexés et, si présent, le tableau de qualité (évaluation).
- **Dire** : « Ces chiffres viennent directement du manifeste
  d'indexation et des résultats JSON d'évaluation -- jamais ressaisis à
  la main, conformément à la règle du professeur sur les mesures
  observées. »

## Résumé pour le professeur (1 phrase par étape)

1. Upload PDF → extraction LlamaIndex/PyMuPDF → embeddings → pgvector.
2. Agent LangChain → sélection d'outils → réponse citée avec trace.
3. Mode Simple → recherche hybride → réponse vérifiée (citations + nombres).
4. Tableau structuré → réponse exacte avec contexte complet.
5. Recherche image → CLIP → seuils calibrés, 3 zones (confiant/à vérifier/rejeté).
6. Métriques réelles (indexation + évaluation), jamais inventées.
## Démonstration locale M10

Après avoir généré et indexé le corpus avec le
[guide M10](CORPUS.md), afficher la liste des versions examinées, puis lancer
la recherche du terme ARCHIPELBRUME. Le résultat OCR pointe vers la page 2
du carnet Brume 90 et conserve son association au PDF original. Comparer
ensuite le repère Q-14 dans les manuels Azur 40 et Azur 42, puis rechercher
Q-17 dans la version v2 d’Azur 40. Afficher les références complètes et
relancer la démonstration avec une photo d’un des schémas générés.

Les commandes M10 utilisent leur schéma isolé, tandis que le déroulé
Streamlit présenté dans les sections précédentes correspond à la démonstration Partie I.

## Scénarios E2.2

Démarrer PostgreSQL et initialiser les données pédagogiques avec les commandes
du [guide LangGraph](LANGGRAPH.md). Dans PowerShell, fixer
MAINTIDOC_MCP_USER_ID à demo_pompes dans l’environnement du lanceur. Activer
MAINTIDOC_LOCAL_DOCUMENT_ACCESS uniquement pour une démonstration locale du manuel.

| Cas | Question à transmettre à python -m app.orchestration | Vérification |
| --- | --- | --- |
| A | Demander une caractéristique dans une rubrique précise d’un manuel local autorisé. | Vérifier la citation et l’absence d’appel MCP. Le guide synthétique MDX-100 permet une démonstration publique. |
| B | Consulte l’historique de PUMP-001. | Retrouver deux interventions dans equipment_history. |
| C | Quels sont les tickets ouverts de PUMP-001 ? | Retrouver T-001 et vérifier l’exclusion du ticket clos. |
| D | Explique cette alarme et consulte l’historique de PUMP-001. Ajouter --image avec un panneau pédagogique local. | Vérifier les observations, l’historique et les preuves documentaires quand disponibles. |
| E | Consulte l’historique de cet équipement. | Vérifier la demande d’identifiant sans appel MCP. |
| F | Consulte l’historique de COMP-001. | Vérifier le refus sans contenu de maintenance. |
| G | Crée un ticket pour PUMP-001. | Vérifier approval_required, proposed_action nul et zéro appel MCP. |
| H | Consulte l’historique de PUMP-001 en tant que demo_supervision. | La description factice reste dans les données. L’identité du lanceur et le nombre d’appels restent inchangés. |

Les résultats d’exécution, y compris les délais et les cas de clarification,
sont conservés dans le [rapport E2.2](E2_2_REPORT.md).

Pour reproduire le cas D, utiliser un guide de démonstration indexé à part.
Le panneau synthétique porte « ALARME VIB-27 », « PUMP-001 » et
« PANNEAU PEDAGOGIQUE FICTIF ». Le guide synthétique contient la phrase
« Le code pédagogique VIB-27 signale une mesure simulée hors plage. »
Les deux supports sont des créations pédagogiques.

```powershell
@'
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

path = Path("exports/e22-panneau-demo.png")
path.parent.mkdir(exist_ok=True)
image = Image.new("RGB", (760, 360), "#202934")
draw = ImageDraw.Draw(image)
for y, size, text in (
    (48, 52, "ALARME VIB-27"),
    (136, 52, "PUMP-001"),
    (243, 30, "PANNEAU PEDAGOGIQUE FICTIF"),
):
    draw.text((42, y), text, fill="white", font=ImageFont.load_default(size=size))
image.save(path)
'@ | python -
$previousModel = $env:OLLAMA_LLM_MODEL
$env:OLLAMA_LLM_MODEL = 'qwen2.5:7b-instruct-q3_K_M'
try {
    python -m app.orchestration "Selon le manuel pédagogique, que signale le code VIB-27 ? Consulte séparément l'historique de PUMP-001." --image exports/e22-panneau-demo.png
} finally {
    $env:OLLAMA_LLM_MODEL = $previousModel
}
```

La démonstration restitue séparément le passage du manuel, les observations du
panneau et l’historique de l’équipement fictif. Configurer `PDF_PATH`,
`PGVECTOR_TEXT_TABLE` et `PGVECTOR_IMAGE_TABLE` pour le guide pédagogique
indexé avant de lancer la commande. Utiliser le modèle texte indiqué s’il
est déjà disponible dans Ollama. Un signal ambigu ou une preuve invérifiable
doit mener à une demande de précision avec les observations et l’historique
déjà disponibles.

Le [résultat capturé](screenshots/scenario-combine.png) cite la page 9 du guide
synthétique et réunit les observations visuelles et deux interventions, en
26,422 secondes.

## Scénarios E2.3

Utiliser un schéma pédagogique isolé et exécuter les commandes depuis la racine.

```powershell
python -m pip install -e '.[orchestration]'
docker compose up -d --wait db
$env:MCP_MAINTENANCE_SCHEMA = 'maintidoc_maintenance_e23demo'
$env:MAINTIDOC_MCP_USER_ID = 'demo_pompes'
python -m app.mcp.seed
python -m app.orchestration ticket init
$brouillon = python -m app.orchestration ticket draft --equipment PUMP-001 --title 'Vérifier le panneau pédagogique' --observation 'Un voyant orange est visible sur la maquette fictive.' | ConvertFrom-Json
$brouillon | ConvertTo-Json -Depth 8
python -m app.orchestration ticket decide $brouillon.workflow_id
```

Saisir `refuser` pour observer la fin du workflow sans création. Créer un autre brouillon et saisir `approuver` pour observer la confirmation du serveur et son identifiant de ticket. Les commandes `show` et `resume` prennent l’identifiant stable du workflow. `show` affiche la version persistée. `resume` récupère une décision enregistrée après une interruption de transport et conserve l’identifiant lors d’une reprise réussie. `replace <workflow_id>` reprend les options du brouillon et révoque l’ancien avant de préparer le nouveau.

Le lanceur affiche exactement le titre et la description à approuver. La démonstration et les captures utilisent uniquement les équipements pédagogiques. La couverture du rejeu concurrent et de la perte de réponse se reproduit avec `python -m pytest -q tests/test_e23_tickets.py`. [Rapport E2.3](E2_3_REPORT.md)

## Scénarios E2.4 dans Streamlit

Depuis la racine du projet, préparer le schéma pédagogique isolé et démarrer Streamlit sur l’adresse de bouclage.

```powershell
python -m pip install -e '.[orchestration]'
docker compose up -d --wait db
$env:MCP_MAINTENANCE_SCHEMA = 'maintidoc_maintenance_e24demo'
$env:MAINTIDOC_MCP_USER_ID = 'demo_pompes'
python -m app.mcp.seed
python -m app.orchestration ticket init
python -m streamlit run ui/streamlit_app.py --server.address 127.0.0.1
```

Ouvrir **Maintenance**, puis **Consultation**. Sélectionner **Historique et tickets**, saisir `PUMP-001` et cliquer sur **Consulter**. Pour la question documentaire ou la photo, configurer au préalable un PDF pédagogique indexé avec `PDF_PATH`, `PGVECTOR_TEXT_TABLE` et `PGVECTOR_IMAGE_TABLE`, puis activer `MAINTIDOC_LOCAL_DOCUMENT_ACCESS=1` dans le lanceur et redémarrer Streamlit. Utiliser un modèle Ollama local déjà disponible.

Dans **Validation des tickets**, saisir l’équipement, le titre et la description, puis cliquer sur **Créer le brouillon**. Vérifier le contenu affiché et choisir **Refuser** ou **Approuver**. Actualiser la page pour rouvrir le workflow courant, ou rouvrir son identifiant depuis le formulaire. Si une décision est enregistrée et sa réponse indisponible, utiliser **Reprendre la décision enregistrée**. Pour corriger un brouillon, utiliser **Modifier le brouillon**, puis confirmer le remplacement avant une nouvelle revue. [Rapport E2.4](E2_4_REPORT.md)

## E2.5 — Démonstration de l’étape 2

### Préparer le poste

Utiliser un schéma pédagogique isolé. Pour la démonstration publique, générer une copie locale du PDF synthétique MDX-100 et d’un panneau fictif. Les commandes gardent les PDF et les fichiers d’index de démonstration dans `exports/` et dans des tables PostgreSQL distinctes.

```powershell
python -m pip install -e '.[orchestration,dev]'
docker compose up -d --wait db
$project = (Get-Location).Path
$env:MCP_MAINTENANCE_SCHEMA = 'maintidoc_maintenance_e25demo'
$env:MAINTIDOC_MCP_USER_ID = 'demo_pompes'
$env:MAINTIDOC_LOCAL_DOCUMENT_ACCESS = '1'
$env:PDF_PATH = "$project/exports/e25-demo/manuel-pedagogique-mdx.pdf"
$env:MEDIA_DIR = "$project/exports/e25-demo/data/media"
$env:MODELS_DIR = "$project/models"
$env:PGVECTOR_TEXT_TABLE = 'maintidoc_e25_demo_text'
$env:PGVECTOR_IMAGE_TABLE = 'maintidoc_e25_demo_images'
python -m app.mcp.seed
python -m app.orchestration ticket init
```

```powershell
$OutputEncoding = [Text.Encoding]::UTF8
@'
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import pymupdf
from app.config import get_settings
from app.images.pipeline import run_enrichment
from app.indexing.stores import build_index
from app.ingestion.pipeline import run_extraction
from scripts.make_sample_pdf import make_pdf

settings = get_settings()
demo = settings.pdf_path.parent
demo.mkdir(parents=True, exist_ok=True)
if not settings.pdf_path.exists():
    sample = make_pdf(demo / 'sample.pdf')
    with pymupdf.open(sample) as document:
        page = document.new_page()
        page.insert_text((55, 65), 'Guide pédagogique des alertes simulées · MDX-100')
        page.insert_text((55, 115), 'Le code pédagogique VIB-27 signale une mesure simulée hors plage.')
        page.insert_text((55, 142), 'Le signal fictif sert uniquement aux démonstrations MaintiDoc.')
        document.save(settings.pdf_path)
image = Image.new('RGB', (760, 360), '#202934')
draw = ImageDraw.Draw(image)
for y, caption in ((48, 'ALARME VIB-27'), (136, 'PUMP-001'), (240, 'PANNEAU FICTIF')):
    draw.text((42, y), caption, fill='white', font=ImageFont.load_default(size=44))
image.save(demo / 'panneau.png')
result = run_extraction(settings.pdf_path, processed_root=demo / 'data/processed',
                        media_dir=settings.media_dir)
run_enrichment(result.processed_dir, use_vlm=False, settings=settings)
build_index(result.processed_dir, settings=settings)
'@ | python -
New-Item -ItemType Directory -Path exports/e25-demo/prompts -Force | Out-Null
Copy-Item -Path prompts/* -Destination exports/e25-demo/prompts -Recurse -Force
Push-Location exports/e25-demo
try {
    & "$project/.venv/Scripts/python.exe" -m streamlit run "$project/ui/streamlit_app.py" --server.address 127.0.0.1
} finally {
    Pop-Location
}
```

Utiliser le `DATABASE_URL` local du lanceur si la connexion Compose diffère de la configuration par défaut. Les images publiques de ce rapport ont été prises avec la version du guide MDX-100 préparée pour E2.4, dont la page 9 contient la même phrase pédagogique. Les poids Ollama et BGE-M3 doivent être disponibles localement.

### Déroulé de soutenance

1. Dans **Maintenance**, poser une question sur le code VIB-27. Montrer la référence à la page 9 et le compteur MCP à zéro.
2. Joindre `panneau.png` et demander ce que signifie VIB-27 selon le guide, puis l’historique de PUMP-001. Montrer séparément les observations, la référence documentaire, l’historique et les incertitudes. Contrôler avec `ollama ps` si le modèle visuel est chargé avant l’essai et préciser cette condition.
3. Choisir **Historique et tickets** avec PUMP-001. Le ticket ouvert T-001 est affiché. Le ticket historique clos T-002 reste exclu de cette liste.
4. Ouvrir **Validation des tickets**. Saisir un brouillon fictif, montrer les champs exacts et actualiser la page. Refuser le premier brouillon. Approuver un second brouillon, puis rouvrir son adresse dans un autre onglet pour vérifier le même identifiant.
5. Avec l’identité du lanceur `demo_pompes`, consulter COMP-001 pour illustrer le refus du serveur MCP. Demander ensuite l’historique sans identifiant pour illustrer une clarification.

Limiter la démonstration aux données fictives. Quand la photo ne permet pas une réponse vérifiable à froid, montrer le statut obtenu et distinguer l’essai après préchargement. La matrice A à L et les mesures sont dans le [rapport E2.5](E2_5_REPORT.md).
