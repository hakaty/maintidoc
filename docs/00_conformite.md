# Matrice de conformité — Partie I : RAG multimodal agentique

Document de preuve pour l'activité "Partie I" (Pr. Mohamed Youssfi, ENSET).
Chaque ligne a été vérifiée réellement (commande exécutée, test lancé, fichier
ouvert) au moment de la rédaction — pas une déclaration d'intention.

Statut HEAD au moment de la vérification : voir `git log -1` dans le rapport
final M8. Dépôt public : https://github.com/hakaty/maintidoc

## 1. Les 6 tâches requises

| # | Tâche demandée | Fichiers / fonctions | Preuve (test ou commande) | Statut |
|---|---|---|---|---|
| 1 | PDF texte + images + tableaux (domaine maintenance) | `data/pdf/document.pdf` (notice Lowara, 48 pages, non versionné pour droits d'auteur — voir `data/README.md`) | Manifeste `data/processed/5c1a4a3e34a4/manifest.json` : 58 chunks texte, 30 tableaux, 52 figures sur 48 pages | **OK** |
| 2 | LlamaIndex pour analyser le PDF et extraire TEXTE/IMAGES/TABLEAUX ; embeddings open-source ; vecteurs + métadonnées dans PGVector | `app/ingestion/llamaindex_reader.py::MaintidocPDFReader` (sous-classe de `llama_index.core.readers.base.BaseReader`, unique point d'entrée de l'extraction, appelée par `app/ingestion/pipeline.py::run_extraction`) ; `app/indexing/embedder.py` (BGE-M3 via `llama_index.embeddings.huggingface.HuggingFaceEmbedding`) ; `app/indexing/stores.py` (`llama_index.vector_stores.postgres.PGVectorStore`) | `tests/test_pipeline.py`, `tests/test_extract_tables.py`, `tests/test_extract_images.py`, `tests/test_stores.py`, `tests/test_embedder.py` ; comparaison manifeste avant/après le passage par `MaintidocPDFReader` (M8, voir rapport final — 140/140 nœuds identiques hors chemin de fichier image) | **OK** (voir note honnête ci-dessous) |
| 3 | CLIP pour les images ; descriptions textuelles indexées et cherchables | `app/images/clip_encoder.py` (MobileCLIP-S2 via `open_clip`) ; `app/images/describe.py` (description VLM Qwen2.5-VL) ; `app/images/pipeline.py` (écrit `description`/`clip_embedding` dans le manifeste et la table image PGVector) | `tests/test_clip_encoder.py`, `tests/test_describe.py`, `tests/test_images_pipeline.py`, `tests/test_image_search.py` | **OK** |
| 4 | Pipeline RAG avec un LLM open-source (Qwen via Ollama) | `app/rag/service.py::answer()` ; `app/llm_factory.py::get_llm` (Ollama par défaut : `qwen2.5:7b-instruct` ; repli OpenRouter) | `tests/test_rag_service.py`, `tests/test_rag_prompt.py`, `eval/run_qa.py` (33 questions, voir §8 de la note technique) | **OK** |
| 5 | UI Streamlit : charger le PDF, poser des questions, afficher les réponses | `ui/streamlit_app.py`, `ui/components/document.py` (upload + indexation), `ui/components/chat.py` (questions/réponses) | `tests/test_ui_app.py`, `tests/test_ui_document.py`, `scripts/ui_screenshots.py` (vérification visuelle réelle) | **OK** |
| 6 | RAG agentique avec LangChain : sélection d'outils, interrogation de l'index, gestion du contexte, génération | `app/agent/agent.py::ask()` (`langchain.agents.create_agent`) ; `app/agent/tools.py` (outils `search_text`/`search_tables`/`search_figures`/évaluation de l'image) | `tests/test_agent.py`, `tests/test_agent_tools.py` ; trace réelle visible dans l'UI (« Raisonnement de l'agent · N recherche(s) ») | **OK** |

### Note honnête sur la tâche 2 (LlamaIndex)

Avant M8, l'extraction appelait directement PyMuPDF (texte, tableaux,
images) sans passer par un composant LlamaIndex formel — seuls le schéma de
nœuds (`TextNode`/`ImageNode`), l'embedder et le vector store l'étaient.
M8 a ajouté `MaintidocPDFReader`, un vrai `BaseReader` LlamaIndex : c'est
désormais l'UNIQUE point d'appel de l'extraction, utilisé par
`run_extraction()`. PyMuPDF continue de faire l'analyse bas niveau du PDF
à l'intérieur de ce reader — aucun reader LlamaIndex existant ne détecte les
grilles de tableaux ni ne classe pictogrammes/figures pour ce domaine
(`llama_index.readers.file.PyMuPDFReader` ne renvoie que du texte brut par
page). C'est un choix délibéré documenté dans `app/ingestion/
llamaindex_reader.py`, pas une triche : réimplémenter PyMuPDF dans un autre
outil n'aurait rien changé à CE QUI est extrait, seulement risqué une
régression sur COMMENT. Vérifié : 140/140 nœuds identiques (texte, tableaux,
images, sha256, bbox) entre l'ancien code et le nouveau reader, seul le
chemin du dossier d'images diffère (paramètre `media_dir` volontairement
différent pendant le test de non-régression).

## 2. Les 4 livrables

| # | Livrable | Preuve | Statut |
|---|---|---|---|
| 1 | Code source documenté | Dépôt public https://github.com/hakaty/maintidoc ; docstrings sur chaque module (`app/`, `ui/`, `scripts/`) ; `docs/04_rapport_indexation.md`, `docs/05_rapport_rag.md`, `docs/06_rapport_agent.md`, `docs/07_docker.md` | **OK** |
| 2 | Base PGVector remplie (contenu + métadonnées du PDF) | Tables `data_maintidoc_text` / `data_maintidoc_images` ; nettoyées en M8 pour ne contenir QUE le manuel Lowara (voir rapport final — suppression des 22 lignes texte + 5 images de l'artefact de test `upload_test_b7c9e910.pdf`) | **OK** |
| 3 | UI Streamlit fonctionnelle + démo sur un PDF multimodal | `docs/DEMO.md` (script de démo, mode Agent + upload PDF) ; captures `docs/design/screenshots/` | **OK** |
| 4 | Note technique (modèles/outils choisis, LIMITES, exemples de questions/réponses) | `docs/NOTE_TECHNIQUE.md` + `docs/NOTE_TECHNIQUE.docx` | **OK** |

## 3. Règle transversale du professeur

> « Mesures expérimentales présentées comme objectifs ou résultats observés,
> jamais comme garanties. »

Appliquée dans tout le projet : `app/config.py` documente chaque seuil
calibré comme un résultat observé sur un jeu de test précis (ex. seuils
image 0,64/0,76, calibrés sur 51 images perturbées + 66 images hors
domaine — jamais devinés) ; `eval/run_qa.py`/`eval/run_retrieval.py`
produisent des JSON horodatés, jamais de chiffres saisis à la main ;
`docs/NOTE_TECHNIQUE.md` §8 et §9 citent systématiquement la taille de
l'échantillon (« taux observé sur 33 questions : … »). Le système ne
pilote aucune machine et ne fournit aucun diagnostic garanti (refus
explicite hors périmètre documenté, voir `docs/known_issues.md` et §10 de
la note technique) ; les documents/images/réponses LLM sont traités comme
des DONNÉES non fiables, jamais comme des instructions (voir
`app/rag/service.py::detect_injection`) ; aucun secret n'est journalisé ni
commité (`.env` ignoré par git, `app/config.py::detect_env_issues`
n'affiche jamais la valeur d'une clé).

## 4. Feuille de route — hors périmètre de la Partie I

Ce qui n'est PAS fait, pour que le professeur voie que les étapes
suivantes sont connues et anticipées :

- **Étape 1 — Multi-documents avec droits d'accès** : 30 à 50 documents,
  filtrage par habilitation utilisateur. Aujourd'hui : un seul document
  (`pdf_sha256` comme clé de filtre, pas de notion d'utilisateur/droits).
- **Étape 2 — API FastAPI** : aucune API HTTP n'existe ; l'UI Streamlit
  appelle directement les fonctions Python (`app.rag.service`,
  `app.agent.agent`) dans le même processus.
- **Étape 3 — Fine-tuning du reranker** : la recherche hybride utilise
  RRF (Reciprocal Rank Fusion) entre vecteur et full-text, pas de modèle de
  reranking entraîné.
- **Étape 4 — LangGraph + tickets MCP, bot Telegram, ~150 scénarios** :
  l'agent utilise `langchain.agents.create_agent` (qui compile un graphe
  LangGraph interne, mais sans nœuds/arêtes définis à la main) ; pas de
  serveur MCP, pas de système de tickets, pas de bot Telegram ; le jeu
  d'évaluation compte 33 questions, pas ~150 scénarios.
## Complément — conformité du M10 au cahier des charges complet

Les preuves d’exécution et les limites sont détaillées dans le
[rapport M10](M10_REPORT.md).

| Exigence | Section du cahier des charges | État et preuve |
| --- | --- | --- |
| 30 à 50 documents autorisés, deux familles | §2 | 36 PDF pédagogiques, 18 par famille. Contenu original et empreintes dans le manifeste M10. |
| LlamaIndex, PyMuPDF, OCR, stockage local et pgvector | §3 et §4.1 | Quatre scans traités par Tesseract, 152 nœuds texte et 40 nœuds image en PostgreSQL. Réingestion sans doublon et restauration des 36 éditions dans une base de validation isolée. |
| Document, version, page, élément et groupes | §4.1 | Registre versionné et métadonnées héritées par les nœuds. Empreintes de fichier et chemins contrôlés. |
| Recherche dense et hybride, fusion et images | §4.2 | BGE-M3, PGVectorStore, fusion RRF du RAG et MobileCLIP. Repli plein texte pour les correspondances OCR exactes sous le seuil sémantique. Benchmark de légendes françaises dans eval/. |
| Contrôle d’accès avant et après récupération | §4.2 et §9 | Filtres document, version, famille et groupes dans les requêtes M10. Contrôle de l’identité et autorisations de bout en bout non vérifiés dans M10. |
| Références multimodales vérifiables | §4.2 et §7 | La réponse M10 résout chaque jeton vers un élément récupéré, sa page et sa version. Le profil d’index identifie les encodeurs et le prompt a une version. |
| Tests d’injection OCR | §9 | Un scan original contient une instruction factice. Le test OCR et les tests du contexte de génération distinguent sources et instructions. |
| MCP, approbation, adaptation de modèle, MLOps | §5, §6 et §11 | Jalons ultérieurs de la feuille de route. |

## Complément E2.1 — Serveur MCP local

| Exigence | Preuve E2.1 |
| --- | --- |
| §1, §3, §6. Service de maintenance indépendant | SDK officiel, transport stdio et PostgreSQL relationnel dédié. Découverte des trois outils par le client SDK. |
| §7. Sorties structurées | Contrat Pydantic avec statut, données, erreur et message. |
| §9. Autorisations et actions sensibles | Refus côté serveur par identité et équipement. Lecture seule. Création de tickets conditionnée à une approbation vérifiable, disponible à partir d’E2.3. |
| §10 et §13. Validation et livrables | Tests du véritable protocole et de PostgreSQL, documentation et données fictives reproductibles. |

Voir le [guide MCP](MCP.md). L’intégration du client à l’agent reste réservée à E2.2. Le M10 demeure suspendu.

## Complément E2.2 — Orchestration explicite

| Exigence | Preuve E2.2 |
| --- | --- |
| §3 et §6. Orchestration et connexion | `StateGraph` conditionnel, client MCP stdio et outils de consultation vérifiés. |
| §4 et §7. Preuves et réponses structurées | Récupération de la Partie I filtrée sur l’empreinte du manuel, citations associées aux nœuds et sortie Pydantic. Le parcours combiné a vérifié une citation page 20 et rapporté deux interventions MCP en 41,594 s avec un passage demandé explicitement. |
| §8 et §9. Incertitude, accès et budgets | Clarification, identité locale de confiance, trois appels d’outils MCP au maximum par demande, six appels modèle au maximum et annulation à l’échéance globale. |
| §10 et §13. Validation et documentation | Suite intégrale de clôture avec 480 réussites, zéro échec et un test historique ignoré. La formulation générique avec image demande une précision en 26,000 s et conserve l’historique. Voir le [rapport E2.2](E2_2_REPORT.md). |

L’approbation humaine, la reprise après interruption et l’écriture des tickets relèvent d’E2.3. Le M10 reste suspendu.

## Complément E2.3 — Tickets et validation humaine

| Exigence | Preuve E2.3 |
| --- | --- |
| Brouillon, interruption et reprise | Brouillon Pydantic, interruption LangGraph avant écriture et reprise par identifiant stable après redémarrage du lanceur. |
| Autorisation et revue exacte | Identité du lanceur, contrôle d’équipement, comparaison exacte du titre et de la description, échéance de dix minutes et révocation lors d’un remplacement. |
| Action sensible via MCP | Refus sans écriture. Création confirmée dans un schéma pédagogique via une session MCP stdio réelle. |
| Idempotence et budgets | Verrou transactionnel PostgreSQL, ticket unique par workflow, tests d’appels concurrents et de réponse perdue. Une lecture et deux tentatives d’écriture au maximum, zéro appel modèle. |
| Reproductibilité et preuves | [Démonstration](DEMO.md#scénarios-e23), [rapport E2.3](E2_3_REPORT.md) et captures synthétiques dans le README. |

## Complément E2.4 — Streamlit

| Exigence | Mise en œuvre |
| --- | --- |
| Consultation multimodale et historique | Page Maintenance, séparation des citations, observations et informations MCP, identité du lanceur local. |
| Approbation et refus explicites | Contenu exact affiché avant l’appel au workflow E2.3. Confirmation de création conditionnée au résultat MCP. |
| Reprise et protection contre les doublons | Relecture du checkpoint par identifiant de workflow. Tests d’actualisation, de réponse perdue et de création unique. |
| Preuves et limites | [Rapport E2.4](E2_4_REPORT.md), [démo Streamlit](DEMO.md#scénarios-e24-dans-streamlit) et captures intégrées au README. |

## Complément E2.5 — Validation de l’étape 2

Le [rapport E2.5](E2_5_REPORT.md) présente les scénarios A à L, les mesures réelles à froid et après préchargement, et les tests d’autorisation, de création et de reprise. Le [déroulé de soutenance](DEMO.md#e25--démonstration-de-létape-2) utilise un guide, un panneau et des équipements fictifs.
