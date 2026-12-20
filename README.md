# MaintiDoc

RAG multimodal agentique sur un document technique de maintenance
(**Partie I** du projet intégrateur).

Le M10 ajoute un corpus local distinct de 36 PDF synthétiques, une
ingestion multidocument avec OCR, des filtres de recherche par métadonnées
et des citations par version. Les commandes, le stockage isolé et les
limites d’usage sont décrits dans le [guide du corpus M10](docs/CORPUS.md).

Un unique PDF de maintenance (texte, images, tableaux) est analysé pour
répondre à des questions techniques : extraction via LlamaIndex, embeddings
texte open-source (BGE-M3) et image (MobileCLIP via open_clip) stockés dans
PostgreSQL + pgvector, génération par un LLM open-source (Qwen via Ollama,
ou OpenRouter en repli), interface Streamlit, puis RAG agentique avec
LangChain.

L’étape E2.2 ajoute un client MCP de consultation et un graphe LangGraph
pour associer les observations d’une image, les sources documentaires et
l’historique de maintenance. E2.3 ajoute la validation humaine des tickets
depuis le lanceur local.

## Vérification E2.2

Sur le poste de référence, la question documentaire sourcée a pris **19,8 s**
et le scénario combiné qui précise le passage à vérifier **41,6 s**. La
demande générique sur l’alarme a rendu une demande de précision en **26,0 s**,
avec deux interventions consultées. La suite complète a donné **480 tests
réussis, zéro échec et un test ignoré**. Ruff a réussi. Voir le
[rapport de clôture](docs/E2_2_REPORT.md) et les [commandes de démonstration](docs/DEMO.md#scénarios-e22).

Les captures publiques utilisent des données pédagogiques. Les panneaux MCP
présentent les résultats réels du serveur local. Le diagramme vient du
graphe compilé.

### Interface Streamlit et graphe LangGraph

![Interface Streamlit sur le guide synthétique MDX-100](docs/screenshots/streamlit.png)

![Diagramme du graphe LangGraph](docs/screenshots/langgraph.png)

### Recherche documentaire et recherche par image

![Réponse Streamlit avec citations du guide synthétique](docs/screenshots/recherche-documentaire-citations.png)

![Figures pédagogiques retrouvées avec MobileCLIP](docs/screenshots/recherche-visuelle.png)

### Outils MCP, historique et scénario combiné

![Outils annoncés par le serveur MCP](docs/screenshots/mcp-outils.png)

![Deux interventions de PUMP-001](docs/screenshots/mcp-historique.png)

Le scénario synthétique a réuni le panneau, l’analyse visuelle, une citation
à la page 9 et l’historique en **26,4 s**.

![Scénario combiné synthétique réussi](docs/screenshots/scenario-combine.png)

### Résultats des tests

![Sortie réelle de la suite pytest](docs/screenshots/tests.png)

## Vérification E2.3 — Tickets et validation humaine

Le lanceur local prépare un brouillon et interrompt LangGraph avant toute
création. Le workflow reprend après une décision explicite. Le serveur MCP
vérifie l’identité, l’équipement et le contenu exact approuvé, puis enregistre
au plus un ticket par workflow. Les [commandes de démonstration](docs/DEMO.md#scénarios-e23)
et le [rapport E2.3](docs/E2_3_REPORT.md) détaillent la persistance et les vérifications.

### Brouillon en attente

La demande et le contenu proposé sont affichés avant la décision.

![Demande et brouillon de ticket en attente](docs/screenshots/e23-brouillon.png)

### Refus et approbation

Le refus laisse les six tickets de démonstration en place.

![Refus humain sans création](docs/screenshots/e23-refus.png)

Après approbation sur un autre brouillon, le serveur confirme la création et
renvoie l’identifiant du ticket.

![Approbation et confirmation de la création MCP](docs/screenshots/e23-approbation.png)

### Appel répété

Les deux réponses MCP portent le même identifiant. Le second appel indique
que le ticket existait déjà.

![Deux appels MCP retournent le même ticket](docs/screenshots/e23-idempotence.png)

### Résultats des tests E2.3

La suite complète a donné **489 réussites, zéro échec et un test ignoré**.
Ruff et `git diff --check` ont réussi. Le test d’export reste ignoré car
`pg_dump` est absent du PATH Windows.

![Sortie réelle de la suite pytest E2.3](docs/screenshots/e23-tests.png)

## Vérification E2.4 — Maintenance dans Streamlit

La page **Maintenance** relie Streamlit aux workflows LangGraph de consultation
et de validation. Elle est accessible avec une identité de démonstration définie
par le lanceur local. Voir le [guide de lancement](docs/DEMO.md#scénarios-e24-dans-streamlit)
et le [rapport E2.4](docs/E2_4_REPORT.md).

### Consultation

![Question documentaire et référence affichées dans Streamlit](docs/screenshots/e24-document.png)

La réponse indique la page 9 du guide synthétique MDX-100.

![Photo pédagogique analysée et réponse avec référence](docs/screenshots/e24-visuel.png)

Le workflow relève le code affiché sur la photo, cite la page 9 et affiche
l’historique MCP de `PUMP-001` dans une section distincte.

![Historique et tickets ouverts pour PUMP-001](docs/screenshots/e24-mcp.png)

Deux interventions et un ticket ouvert sont affichés dans des sections dédiées.

### Revue et décision

![Brouillon de ticket exact après actualisation](docs/screenshots/e24-brouillon.png)

Le même brouillon reste disponible après actualisation du navigateur.

![Refus sans création dans Streamlit](docs/screenshots/e24-refus.png)

Le schéma pédagogique comptait six tickets avant et après le refus.

![Ticket confirmé dans Streamlit après approbation](docs/screenshots/e24-creation.png)

L’approbation a fait passer le total à sept tickets. Le double clic et la
reprise dans un second onglet ont conservé le même identifiant.

### Vérification

![Bilan réel de la suite pytest E2.4](docs/screenshots/e24-tests.png)

La suite complète a donné **497 réussites, zéro échec et un test ignoré**.
Le test d’export historique reste ignoré faute de `pg_dump` dans le PATH Windows.

## Avancement

| #  | Milestone                                  | Statut |
|----|---------------------------------------------|--------|
| 1  | Socle & choix du PDF                        | ✅ |
| 2  | Extraction LlamaIndex (texte, images, tableaux) | ✅ |
| 3  | Images : MobileCLIP + descriptions          | ✅ |
| 4  | Vectorisation PGVector                      | ✅ |
| 5  | RAG : requête & génération                  | ✅ |
| 6  | Interface Streamlit                         | ✅ |
| 7  | RAG agentique LangChain                     | ✅ |
| 8  | Conformité, note technique, démo, release   | ✅ |
| 9  | Audit et planification                     | ✅ |
| 10 | Corpus multidocument, OCR et métadonnées    | Suspendu, voir le [rapport technique M10](docs/M10_REPORT.md) |

## Feuille de route officielle

| Étape | Périmètre et progression |
| --- | --- |
| 1 | RAG multimodal. Partie I terminée. Travaux M10 suspendus. |
| 2 | Orchestration agentique et MCP. [E2.1, serveur de maintenance](docs/MCP.md) · [E2.2, client et graphe explicite](docs/LANGGRAPH.md) · [E2.3, approbation humaine](docs/E2_3_REPORT.md) · [E2.4, interface Streamlit](docs/E2_4_REPORT.md). |
| 3 | Fine-tuning. |
| 4 | Telegram/Discord, sécurité et déploiement. |

## Documents de la Partie I

- [docs/00_conformite.md](docs/00_conformite.md) -- matrice de conformité
  (6 tâches + 4 livrables, preuves).
- [docs/NOTE_TECHNIQUE.md](docs/NOTE_TECHNIQUE.md) /
  `docs/NOTE_TECHNIQUE.docx` -- choix techniques, limites, exemples de
  questions/réponses réels, évaluation.
- [docs/DEMO.md](docs/DEMO.md) -- script de démonstration (7-10 min).

## Démarrage

Voir [docs/setup.md](docs/setup.md). Le code est généré milestone par
milestone (voir `prompts/`).

### Tests

La suite complète utilise le groupe de dépendances `orchestration`, PostgreSQL
et les données Tesseract du M10. Voir les guides [MCP](docs/MCP.md) et [corpus](docs/CORPUS.md).

```powershell
python -m ruff check .
python -m pytest -q
```

## Interface Streamlit

```bash
make ui
# ou directement :
python -m streamlit run ui/streamlit_app.py
```

Voir `docs/05_rapport_rag.md` pour les métriques d'évaluation du RAG
affichées en lecture seule dans l'onglet Document.

## Lancer avec Docker

Voir aussi [docs/07_docker.md](docs/07_docker.md) pour l'architecture et les
choix techniques. Commandes PowerShell, à exécuter depuis la racine du
projet.

**Prérequis** : Docker Desktop installé et démarré. Pour le PC avec carte
GPU (vous), Ollama natif sur Windows (`ollama serve`) — **jamais** dans
Docker sur cette machine.

### Vous (GPU, Ollama natif)

```powershell
Copy-Item .env.example .env
# Dans .env : LLM_PROVIDER=ollama (déjà la valeur par défaut)
docker compose --profile app build
docker compose --profile app up -d
```

Ouvrez http://127.0.0.1:8501 — les réponses passent par votre Ollama natif
(`host.docker.internal:11434`).

### Votre collègue (sans GPU, OpenRouter)

```powershell
Copy-Item .env.example .env
# Dans .env : LLM_PROVIDER=openrouter, puis collez votre clé dans
# OPENROUTER_API_KEY (jamais commitée, jamais partagée)
# Copiez le zip d'export reçu dans data/ (seul dossier monté dans le
# conteneur) avant de lancer l'import, par ex. :
Copy-Item maintidoc_export_20261122_015343.zip data\
docker compose --profile app up -d db
docker compose --profile app run --rm app python -m scripts.import_index data/maintidoc_export_20261122_015343.zip
docker compose --profile app up -d
```

Le premier `up -d db` suffit à démarrer la base pour l'import ; le dernier
`up -d` démarre l'application complète. Aucune ingestion à relancer : l'index
déjà construit est importé tel quel.

### Arrêter / redémarrer / logs / mettre à jour

```powershell
docker compose --profile app stop          # arrêter (les données persistent)
docker compose --profile app restart app   # redémarrer juste l'app
docker compose --profile app logs -f app   # suivre les logs
docker compose --profile app down          # arrêter ET supprimer les conteneurs (les volumes restent)
docker compose --profile app build --no-cache app && docker compose --profile app up -d  # mettre à jour après un changement de code
```

### Dépannage

- **Docker Desktop est arrêté** : relancez Docker Desktop, attendez l'icône
  verte, puis relancez les commandes `docker compose`.
- **Le port 8501 est déjà utilisé** : un autre programme l'occupe —
  changez le port côté hôte dans `docker-compose.yml` (`"127.0.0.1:8502:8501"`
  par exemple) et utilisez http://127.0.0.1:8502.
- **Ollama injoignable depuis le conteneur** : vérifiez qu'Ollama tourne
  bien nativement (`ollama list` dans un terminal Windows, pas dans le
  conteneur), et que `OLLAMA_BASE_URL=http://host.docker.internal:11434`
  dans `docker-compose.yml` (déjà la valeur par défaut, ne pas la remplacer
  par `127.0.0.1` qui, dans un conteneur, désigne le conteneur lui-même).
- **Premier démarrage lent** : les modèles (BGE-M3, MobileCLIP) se
  téléchargent une seule fois dans le volume `hf_cache` — les démarrages
  suivants sont rapides. Voir docs/07_docker.md pour les durées mesurées.
