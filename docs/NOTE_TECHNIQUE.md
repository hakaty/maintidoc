# Note technique — MaintiDoc, Partie I : RAG multimodal agentique

Activité « Partie I : RAG multimodal agentique » — Pr. Mohamed Youssfi (ENSET).
Dépôt : https://github.com/hakaty/maintidoc

Tous les chiffres de ce document sont des **résultats observés** sur un jeu
de test précis, jamais des garanties (règle transversale du professeur).
Chaque mesure indique sa taille d'échantillon.

## 1. Contexte et objectif

MaintiDoc est un assistant destiné à un **technicien de maintenance**
consultant un manuel technique (ici : notice d'installation et d'entretien
d'une pompe Lowara série CEA/CIE/CA, 48 pages, texte + tableaux + figures/
pictogrammes). L'objectif est de répondre en français à des questions sur
ce manuel, avec citation systématique de la page source, et de rechercher
un pictogramme ou une pièce par photo.

**Le système ne pilote aucune machine et ne fournit aucun diagnostic
garanti.** Il cite une page du manuel ; c'est au technicien de vérifier et
d'appliquer le jugement professionnel requis. Les documents, images et
réponses du modèle sont traités comme des **données non fiables** (jamais
comme des instructions) — voir `app/rag/service.py::detect_injection`.

## 2. Architecture

Deux flux, conformes au schéma du professeur :

```
INDEXATION
PDF -> MaintidocPDFReader (LlamaIndex BaseReader, PyMuPDF à l'intérieur)
     -> TextNode / ImageNode (texte, tableaux, figures)
     -> embeddings (BGE-M3 texte, MobileCLIP image)
     -> PGVector (table texte + table image, métadonnées JSONB)

REQUÊTE (architecture principale : agent)
Streamlit -> LangChain AGENT (create_agent)
     -> outils (search_text / search_tables / search_figures / image)
     -> PGVector (recherche hybride vecteur + plein texte, RRF)
     -> LLM (Qwen, Ollama ou OpenRouter) -> réponse citée [p. N]
(Mode Simple : le même générateur, sans boucle d'outils -- un seul appel
de recherche hybride puis une seule génération. Présenté comme le chemin
rapide/vérifié, voir §8.)
```

Diagramme : `docs/design/architecture.png` (généré par
`scripts/generate_architecture_diagram.py`, reproductible).

## 3. Choix techniques

| Choix | Pourquoi | Alternative envisagée |
|---|---|---|
| LlamaIndex + PyMuPDF | Schéma de nœuds standard (`TextNode`/`ImageNode`), vector store PGVector prêt à l'emploi ; PyMuPDF est le seul outil testé qui extrait les grilles de tableaux cellule par cellule et compose les images avec canal alpha (SMask) sans fond noir | `pdfplumber` (tableaux moins fiables sur ce PDF), reader LlamaIndex natif (`PyMuPDFReader`, texte brut seulement) |
| Tesseract (réservé) | Prêt pour un futur PDF scanné (`scanned_pages` détecté) ; non utilisé sur ce manuel (0 page scannée) | Aucune, car non nécessaire ici |
| BGE-M3 | Embeddings multilingues open-source, denses + sparse, bons résultats sur du français technique | `sentence-transformers/all-MiniLM` (anglais-centré) |
| MobileCLIP-S2 | Embeddings image légers (CPU-compatibles), encodeur texte anglais utilisable pour une recherche image→image sans dépendre du texte | OpenCLIP grand modèle (trop lourd pour un GPU 6 Go partagé avec le LLM) |
| Qwen2.5-VL 3B (description d'images) | Modèle vision-langage léger, tourne sur le même GPU 6 Go qu'au moment de l'enrichissement (pas en continu) | GPT-4V/Claude Vision (API payante, documents envoyés à un tiers) |
| PostgreSQL + pgvector | Recherche hybride (vecteur + full-text français), HNSW, RRF (Reciprocal Rank Fusion) ; une seule base pour texte et image | Qdrant/Milvus (infra supplémentaire, pas de full-text français natif) |
| Qwen2.5 7B q3_K_M via Ollama | Tient dans un GPU 6 Go (RTX 3060 Laptop), génération locale sans clé API | Un modèle plus grand (ne tient pas en 6 Go) |
| Bascule OpenRouter | Permet de tourner sans GPU (collègue testé, voir §11) | Obliger tout le monde à avoir un GPU (non réaliste) |
| Agent LangChain (`create_agent`) | Sélection d'outils dynamique, limite de nombre d'appels (`ToolCallLimitMiddleware`), traçabilité (« ledger » de preuves) | LangGraph fait à la main (complexité ajoutée sans bénéfice ici) |
| Streamlit | Développement rapide d'une UI de démonstration, pas de frontend séparé à maintenir | FastAPI + frontend React (hors périmètre Partie I, voir §12) |
| Docker | Portabilité pour le collègue sans GPU (CPU par défaut) tout en gardant Ollama natif sur la machine GPU | Tout en conteneur, y compris Ollama (perd l'accès direct au GPU hôte) |

## 4. Pipeline d'ingestion

Chiffres réels (manifeste `data/processed/5c1a4a3e34a4/manifest.json`,
PDF de 48 pages) :

| Étape | Résultat observé |
|---|---|
| Chunks de texte | 58 |
| Tableaux | 30 |
| Figures conservées | 52 (dont 0 vectorielles) |
| Images écartées | 2 (trop petites) |
| Pages scannées | 0 |

L'extraction passe désormais par `MaintidocPDFReader`
(`llama_index.core.readers.base.BaseReader`), unique point d'appel des
fonctions PyMuPDF (voir `docs/00_conformite.md` pour l'accounting honnête
de ce choix).

## 5. RAG (mode Simple)

- **Recherche hybride** : vecteur (BGE-M3) + plein texte français
  (PostgreSQL `tsvector`), fusion par RRF (Reciprocal Rank Fusion).
- **Seuil de refus** : `rag_min_score = 0.50` -- en dessous, aucun contexte
  n'est jugé pertinent, le modèle n'est pas appelé.
- **Vérification de citation** : chaque `[p. N]` généré doit correspondre
  à une page réellement présente dans le contexte fourni ; les citations
  hors contexte sont supprimées (`citations_corrected`).
- **Vérification des nombres** (« number-grounding ») : un nombre cité qui
  n'apparaît pas dans le contexte déclenche une régénération ; s'il reste
  non vérifié après régénération, la réponse est marquée
  `numbers_unverified` plutôt que silencieusement acceptée (observé sur la
  question « démarrages par heure », §9, exemple 5).
- **Règle de refus** : « *Le manuel ne contient pas d'information
  suffisante pour répondre à cette question.* » si le meilleur score est
  sous le seuil.
- **Sécurité anti-injection** : `detect_injection()` repère les tentatives
  d'instruction dans le texte du document/de la question (« ignore les
  instructions précédentes », etc.) -- le contenu du PDF/de l'image est
  toujours traité comme une donnée, jamais comme une instruction.

## 6. Agent (architecture principale)

L'agent (`app/agent/agent.py::ask`) est un **planificateur + générateur
éprouvé** : la boucle `langchain.agents.create_agent` décide UNIQUEMENT
quels outils appeler (`search_text`, `search_tables`, `search_figures`,
recherche par image) ; le texte final de la boucle elle-même est jeté --
la réponse réelle est écrite par le MÊME générateur que le mode Simple,
avec les preuves (« ledger ») accumulées par les outils. Limite de 4
appels d'outils (`agent_max_tool_calls`), délai maximal 90 s
(`agent_timeout_seconds`). En cas d'échec de l'agent (hors erreur
OpenRouter identifiée, voir §10), repli automatique vers le mode Simple.
La trace de chaque recherche (outil, requête, nombre de résultats, durée)
est affichée dans l'UI (« Raisonnement de l'agent · N recherche(s) »).

## 7. Recherche par image

MobileCLIP-S2 encode la photo et la compare aux embeddings des figures du
manuel. Seuils calibrés (jamais devinés) sur 51 images de figures
perturbées + 20 simulations de « photo d'écran » (moiré, perspective,
reflet, sous-échantillonnage, recadrage partiel) contre 66 images hors
domaine générées localement dans 11 familles :

- `image_min_score = 0.64` (rejet sous ce seuil) : rappel@3 en domaine =
  95,8 %, rejet hors domaine = 80,3 % (observé sur ce jeu de calibration).
- `image_review_score = 0.76` (correspondance confiante au-dessus) : point
  où le rejet hors domaine atteint 100 % sur ce même jeu.
- Entre les deux : zone « Correspondances possibles — à vérifier » (UI à 3
  zones : confiant / à vérifier / rejeté).

Exemple réel (§9) : photo de pompe Lowara → score 0,860, confiant ; photo
de pompe Scuba non liée au manuel → score 0,477, rejetée.

## 8. Évaluation

Jeu de questions `eval/qa_gold_v1.yaml` : **33 questions** (22 de base, 6
paraphrases, 3 sans réponse dans le manuel, 2 adversariales), écrites en
lisant le PDF réel. Résultats générés par `eval/run_qa.py`
(`eval/results_simple_after.json` / `eval/results_agent_after.json`),
jamais ressaisis à la main.

| Métrique (n = 33) | Simple | Agent |
|---|---|---|
| Taux de bonne page citée | 89,3 % | 75,0 % |
| Citations valides | 100 % | 100 % |
| Bonne gestion du refus | 90,9 % | 81,8 % |
| Cas adversariaux bien gérés | 100 % | 100 % |
| Groundedness moyenne | 0,96 | 0,932 |
| Latence médiane | 10 531 ms | 9 858 ms |
| Latence p95 | 24 046 ms | 23 595 ms |
| Débit moyen (tokens/s) | 8,8 | 21,0 |

Le mode **Simple est retenu par défaut** dans l'UI car son taux observé de
bonne page citée est supérieur sur ce jeu de 33 questions, malgré un débit
de génération plus faible ; l'Agent reste le mode mis en avant pour sa
capacité à chercher dans plusieurs index (texte/tableaux/figures) avant de
répondre. Variance observée : sur des exécutions répétées de la même
question en mode Agent, un refus occasionnel a été observé là où le mode
Simple répond correctement (voir §10, limites).

## 9. Exemples de questions/réponses (réels, exécutés le 2026-11-26)

1. **Simple, texte** — « Quelle classe de résistance à la compression le
   béton doit-il avoir ? »
   → *« Le béton doit avoir une classe de résistance à la compression de
   C12/15 [p. 20]. »* — 17,0 s, aucune erreur.

2. **Simple, pictogramme** — « Quel pictogramme de sécurité signale un
   risque d'atmosphère explosive ? »
   → *« Le pictogramme de sécurité qui signale un risque d'atmosphère
   explosive est le suivant : un triangle jaune avec un triangle noir à
   l'intérieur, contenant les lettres 'EX' [p. 5, tableau]. »* — 2,7 s.

3. **Agent, procédure** — « Comment installer la pompe verticalement ? »
   → *« Pour installer la pompe verticalement, suivez ces étapes : 1.
   Installer l'unité sur une base en béton ou en métal, suffisamment
   robuste pour assurer un support permanent et rigide, voir Exigences de
   la base en béton [p. 19]. 2. Placer l'unité en position verticale par
   rapport au sol [p. 19]. 3. (…) »* — 61,5 s, 1 recherche d'outil.

4. **Simple, hors périmètre (refus correct)** — « Quelle est la capitale
   de la France ? »
   → *« Le manuel ne contient pas d'information suffisante pour répondre
   à cette question. »* — 0,2 s (aucun appel LLM : score de recherche sous
   le seuil de refus).

5. **Simple, tableau** — « Combien de démarrages par heure au maximum sont
   autorisés pour une unité dont la puissance nominale est comprise entre
   18,5 et 22 kW ? »
   → *« Selon le tableau de la [p. 40], pour une unité dont la puissance
   nominale est comprise entre 18,5 et 22 kW, le nombre maximum de
   démarrages à intervalles réguliers par heure est de 24 [p. 40]. »* —
   17,6 s (une régénération automatique a eu lieu : le nombre « 24 » n'était
   pas directement grounded au premier essai, revérifié avec succès après
   régénération).

6. **Agent, dépannage** — « Que faut-il faire si le dispositif de
   protection à courant différentiel résiduel (RCD) s'est déclenché et que
   l'unité ne s'allume pas ? »
   → *« (…) 1. Réinitialiser le dispositif de protection à courant
   différentiel résiduel (RCD) [p. 35, tableau]. 2. Vérifier si le
   dispositif de protection à courant (…) »* — 26,8 s, 1 recherche d'outil.

7. **Recherche par image, acceptée** — photo d'une pompe Lowara
   (`data/test_photos/images.jpg`) → meilleure correspondance page 1,
   score 0,860 (≥ 0,76, confiante).

8. **Recherche par image, rejetée** — photo d'une pompe Scuba non liée au
   manuel → score 0,477 (< 0,64), rejetée : « Aucune figure du manuel ne
   ressemble à cette image. »

## 10. Limites (honnêtes)

- **Variance de l'agent** : sur le jeu de 33 questions, le taux de bonne
  page citée en Agent (75,0 %) est inférieur à celui de Simple (89,3 %) ;
  des exécutions répétées de la même question peuvent donner un refus
  occasionnel là où Simple répond correctement.
- **Latence p95 en Simple** : 24 046 ms observé sur 33 questions -- une
  minorité de questions prennent nettement plus longtemps que la médiane
  (10 531 ms).
- **GPU 6 Go** : contraint le choix du LLM (7B quantifié en q3_K_M) ; pas
  de marge pour un modèle plus grand ni pour charger le LLM texte et le
  VLM simultanément en continu.
- **Encodeur texte de MobileCLIP-S2 anglais uniquement** : la recherche
  image→texte en français n'est pas fiable ; seule la recherche
  image→image (photo contre figures indexées) est utilisée dans l'UI.
- **Un seul document** : pas de notion de droits d'accès ni de filtrage
  multi-documents (voir feuille de route, `docs/00_conformite.md`).
- **Qualité de description VLM** : les descriptions de figures générées
  par Qwen2.5-VL 3B ne sont pas vérifiées manuellement une par une ; des
  erreurs de description isolées sont possibles.
- **Blocage pyarrow sous Windows (Application Control)** : contourné
  en évitant toute dépendance applicative sur `pyarrow` (voir
  `docs/known_issues.md`).
- **Noms de modèles OpenRouter instables** : `qwen/qwen-2.5-7b-instruct`
  et `qwen/qwen-2.5-vl-3b-instruct` ont disparu du catalogue (404) entre
  la mise en place initiale et M8 ; remplacés par
  `qwen/qwen3-30b-a3b-instruct-2507` et `qwen/qwen3-vl-8b-instruct`
  (vérifiés en direct sur `GET https://openrouter.ai/api/v1/models` le
  2026-11-26) -- à re-vérifier périodiquement.
- **Confusion page/numéro observée une fois** (`docs/known_issues.md`) :
  une réponse a confondu un numéro de page avec un numéro de pictogramme
  sur la question du symbole « atmosphère explosive » ; non corrigé
  (portée UI-only de ce jalon-là).

## 11. Reproductibilité

- **Natif (GPU)** : `docs/setup.md` -- Python 3.11, `.venv`, Ollama local.
- **Docker (propriétaire GPU)** : `docker compose --profile app build &&
  docker compose --profile app up -d` (Ollama natif sur l'hôte, le reste en
  conteneur CPU) -- voir `README.md` et `docs/07_docker.md`.
- **Docker (collègue, sans GPU, OpenRouter)** : résultat réel observé --
  app en bonne santé, **388 passages + 52 figures importés**, réponse test
  « C12/15 [p. 20] » en **28,2 s** au premier appel (embeddings CPU), avec
  génération OpenRouter en **2,4 s**. Les noms de modèles OpenRouter
  changent dans le temps : si un modèle 404, re-vérifier
  `GET https://openrouter.ai/api/v1/models` et mettre à jour
  `OPENROUTER_LLM_MODEL`/`OPENROUTER_VLM_MODEL` dans `.env` (aucun
  changement de code nécessaire).
- **Export/import d'index** : `scripts/export_index.py` /
  `scripts/import_index.py` -- permet de réutiliser un index déjà construit
  sans refaire l'ingestion/VLM sur une machine sans GPU.

## 12. Perspectives (hors périmètre de la Partie I)

Voir `docs/00_conformite.md` §4 pour le détail : Étape 1 (30-50 documents
avec droits d'accès), Étape 2 (API FastAPI), Étape 3 (fine-tuning du
reranker), Étape 4 (LangGraph + tickets MCP, bot Telegram, ~150
scénarios).
