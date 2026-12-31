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

La page 7 montre le schéma pompe-vanne. Les aplats bleu (page 2) et vert
(page 4) sont des images de test présentes telles quelles dans le PDF
synthétique MDX-100. Leurs légendes figurent séparément dans le document.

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

## E2.5 — Validation et démonstration de l’étape 2

La validation rejoue le parcours avec photographie, preuve documentaire et
historique MCP, puis la revue et la création d’un ticket sur des données
fictives. Le refus a laissé **six tickets** dans la base de démonstration.
L’approbation a porté le total à **sept**, puis le double clic et la reprise
dans un second onglet ont conservé le même identifiant.

Les captures E2.4 du parcours combiné, du brouillon, du refus et de la création
restent affichées ci-dessus. Les nouveaux contrôles montrent les cas d’accès
interdit, de panne PostgreSQL et de récupération partielle à froid. Voir le
[rapport de validation](docs/E2_5_REPORT.md) et le
[déroulé de soutenance](docs/DEMO.md#e25--démonstration-de-létape-2).

![Accès à l’équipement refusé par MCP](docs/screenshots/e25-acces-refuse.png)

Le compte de démonstration des pompes demande un compresseur et reçoit un refus,
sans accès à l’historique de cet équipement.

![Indisponibilité de PostgreSQL dans l’interface](docs/screenshots/e25-indisponibilite.png)

Une instance de test vise un port PostgreSQL fermé. La page signale la panne
et le nombre de tickets reste inchangé.

![Premier essai photo à froid avant la correction du transport](docs/screenshots/e25-photo-froid.png)

Le premier essai à froid a restitué les observations et les interventions.
La génération du texte a échoué et la page a demandé une précision. Après
correction du client HTTP, le scénario combiné a cité la page 9 et retourné
l’historique MCP en **34,9 s à froid** et **24,8 s après préchargement**.

![Résultats de la suite pytest E2.5](docs/screenshots/e25-tests.png)

La suite intégrale a donné **498 réussites, aucun échec et un test ignoré**.
L’export et la restauration ont réussi en relance ciblée avec le binaire
`pg_dump` local explicitement ajouté au PATH du test.

## M10 — Corpus multidocument, OCR et métadonnées

Les **36 PDF pédagogiques** couvrent 18 documents sur les pompes centrifuges
et 18 sur les compresseurs industriels. PostgreSQL + pgvector a indexé
**152 nœuds textuels et 40 nœuds visuels**. Tesseract a lu les quatre pages
scannées. La réingestion n’a créé aucun doublon. La restauration a récupéré
les 36 éditions et confirmé les empreintes des 76 fichiers.

![Indexation des deux familles et résultats des recherches OCR](docs/screenshots/m10-ingestion-ocr.png)

Les repères fictifs `ARCHIPELBRUME` et `NECTARLUCIDE` renvoient aux pages 2
de leurs guides. Le repli plein texte retrouve les termes OCR exacts que
le seuil sémantique écarte, en conservant les filtres.

![Recherche par image et citations de plusieurs éditions](docs/screenshots/m10-recherche-citations.png)

MobileCLIP retrouve la figure Azur 40 dans l’index restauré. Les références
document, version, page et élément distinguent les deux éditions d’Azur 40
et le guide Nectar 43. Les filtres de groupe sont destinés à l’usage local.
Voir le [guide du corpus](docs/CORPUS.md) et le
[rapport de reprise](docs/M10_REPORT.md#reprise-après-e25).

![Résultat de la suite pytest complète après le correctif M10](docs/screenshots/m10-tests.png)

La suite complète a donné **500 réussites, zéro échec et zéro test ignoré**.
Elle inclut les tests MCP, LangGraph, Streamlit et la restauration historique.

## E3.1 — Référence avant fine-tuning

Le classement hybride M10 a été mesuré sur **24 questions**, dont 16 dans
l’ensemble test. Les annotations relient 40 jugements à des passages vérifiés
dans les PDF synthétiques et l’index. La revue humaine reste en attente.

| Recherche sur les 24 questions | Recall@5 | nDCG@5 | MRR@10 |
| --- | ---: | ---: | ---: |
| Sans reformulation | 0,9375 | 0,9485 | 1,0000 |
| Avec reformulations Ollama | 0,9514 | 0,9418 | 0,9792 |

![Mesures réelles du classement E3.1 et résultats par ensemble](docs/screenshots/e31-classement-reference.png)

Les chiffres proviennent de BGE-M3 et PostgreSQL sur un index isolé, sans
reranker. Les **41 tests ciblés** ont réussi. Le
[rapport E3.1](docs/E3_1_REPORT.md) présente la séparation des ensembles,
le modèle recommandé et les limites du pilote.

## E3.2 — Dataset candidat du reranker

**Partiellement terminée, en attente de revue humaine.** La recherche hybride
M10 a fourni **1 076 triplets candidats** pour 138 questions ancrées dans les
PDF. Les négatifs proviennent de candidats proches, comme une autre révision,
un autre modèle ou un tableau apparenté. Les frontières documentaires E3.1
donnent 95 triplets train, 90 validation et 891 test.

![Construction réelle des candidats par la recherche hybride M10](docs/screenshots/e32-construction.png)

![Statistiques par ensemble, famille et statut de revue](docs/screenshots/e32-statistiques.png)

Les contrôles automatiques ont validé les références et la séparation. Les
**1 076 triplets restent en attente, zéro a été accepté par une personne**.
Le [guide de revue](docs/RERANKER_DATASET.md) décrit le CSV et les décisions.

![Triplet candidat réel avec document, version, page et élément](docs/screenshots/e32-triplet.png)

![Aperçu de la revue locale des deux passages et de leurs sources](docs/screenshots/e32-revue.png)

![Contrôles de doublons, de fuites et de reproductibilité](docs/screenshots/e32-controles.png)

![Résultat réel de la suite pytest E3.2](docs/screenshots/e32-tests.png)

La suite complète a donné **528 réussites, zéro échec et zéro test ignoré**.
Ruff et `git diff --check` ont réussi.

Voir le [rapport E3.2](docs/E3_2_REPORT.md) pour les tests, les limites du
corpus et les validations restantes avant l’entraînement.

## E3.2-AUTO — Audit automatique du dataset

L’audit relit les triplets de l’index PostgreSQL isolé sur les PDF synthétiques, y compris l’OCR et les tableaux. Ollama local vérifie le lien question–positif et la difficulté du négatif. Une contre-expertise examine les cas douteux à partir des pages originales. Les réparations restent dans leur ensemble de départ et l’évaluation historique E3.1 est préservée.

Les **900 candidats initiaux** ont été analysés et **801** contre-expertisés. Le lot automatique retient **143 triplets**, dont **12 corrections confirmées**, répartis en **122 apprentissage, 14 validation et 7 test**. Sur les 200 cas signalés précédemment, 25 ont reçu un verdict tranché. Les **24 triplets acceptés humainement** restent tracés dans le journal local, indépendamment du score automatique. Le lot reste sous le seuil de 800 et le sous-ensemble test exporté ne couvre pas Nectar 43. La préparation à E3.3 reste bloquée.

Le journal d’exécution trace l’analyse structurée et la recherche de remplaçants dans le corpus existant.

![Exécution réelle de la validation automatique sur le corpus isolé](docs/screenshots/e32-auto-execution.png)

Le rapport des cas signalés distingue les acceptations, les refus, les corrections et les incertitudes persistantes.

![Résolution des cas incertains et des refus signalés](docs/screenshots/e32-auto-resolution.png)

Chaque ensemble est exporté avec ses références et ses deux statuts, automatique et humain.

![Statistiques réelles du dataset automatique exporté](docs/screenshots/e32-auto-statistiques.png)

Le contrôle de préparation évalue séparément le lot automatique et le journal de validation humaine.

![Contrôles de préparation et sonde CUDA](docs/screenshots/e32-auto-controle.png)

La suite complète compte **553 réussites, zéro échec et zéro test ignoré**. Ruff et `git diff --check` ont réussi.

![Extrait réel de la sortie de la suite pytest E3.2-AUTO](docs/screenshots/e32-auto-tests.png)

Les JSONL et le manifeste restent dans `exports/e32-auto-final/`. Voir le [rapport E3.2-AUTO](docs/E3_2_REPORT.md#e32-auto--audit-approfondi-des-annotations) et le [guide de reproduction](docs/RERANKER_DATASET.md#validation-automatique-approfondie).

## E3.2-FINAL — Validation humaine assistée

La revue groupée présente le positif une seule fois par question, avec une ligne par négatif et son texte intégral accessible. L’analyse locale a traité les **900 triplets** en **200 groupes** et produit **700 recommandations d’acceptation, 3 de refus et 197 à examiner**. Au début de la vérification, la base contenait **8 acceptations humaines** et **200 groupes restaient à vérifier**. La sélection assistée prépare les cases. Le relecteur confirme la décision sur la sélection.

Le tableau de bord distingue les recommandations de la progression humaine par ensemble.

![Tableau de bord des recommandations et des décisions humaines](docs/screenshots/e32-final-tableau.png)

La validation groupée applique une action explicite aux cases cochées.

![Sélection de plusieurs triplets et actions de validation groupée](docs/screenshots/e32-final-groupe.png)

Chaque ligne permet de lire le négatif intégralement avec sa référence et le motif de recommandation.

![Textes de plusieurs négatifs de la même question et leurs recommandations](docs/screenshots/e32-final-negatifs.png)

La progression et le groupe courant sont récupérés depuis le journal local après redémarrage.

![Progression et groupe repris après redémarrage de Streamlit](docs/screenshots/e32-final-reprise.png)

La suite complète a réussi avec **540 tests**, zéro échec et zéro test ignoré. Ruff et `git diff --check` ont réussi.

![Extrait réel du journal pytest E3.2-FINAL](docs/screenshots/e32-final-tests.png)

Suivre le [guide de lancement et d’export](docs/RERANKER_DATASET.md#validation-assistée-par-question) et le [rapport de vérification](docs/E3_2_REPORT.md#e32-final--revue-assistée-par-question). Le contrôle de préparation bloque l’entraînement tant que les conditions de revue humaine restent incomplètes.

## E3.2-FIX — Lot équilibré et revue locale

Le lot de revue contient **900 candidats**, répartis en **630 apprentissage,
135 validation et 135 test**. Les 14 nouvelles fiches portent l’index isolé
à 50 éditions. Les deux familles sont présentes dans chacun des trois
ensembles. La réserve de test historique et le jeu E3.1 sont conservés.

![Interface locale de revue des triplets avec sources et décisions](docs/screenshots/e32-fix-revue.png)

L’interface affiche les deux passages, écrit chaque décision dans SQLite
et reprend au triplet mémorisé. Les 900 candidats restent en attente.
La suite complète compte **534 tests réussis**. Ruff et `git diff --check` réussissent.

![Reprise après redémarrage de l’interface et commandes d’export](docs/screenshots/e32-fix-reprise.png)

Depuis la racine du projet, lancer la revue sur le port 8512.

```powershell
.\.venv\Scripts\python.exe -m streamlit run eval/reranker/review_app.py --server.address 127.0.0.1 --server.port 8512 -- --dataset exports/e32-fix/candidates.jsonl --state exports/e32-fix/review.sqlite3
```

Voir le [guide de revue locale](docs/RERANKER_DATASET.md#revue-locale-du-lot-équilibré)
et le [bilan E3.2-FIX](docs/E3_2_REPORT.md#équilibrage-et-revue-locale).

## E3.2-RECOVERY — Reprise déterministe après interruption

La reprise part de `518cced`. Les 803 cas incertains hérités d’E3.2-AUTO ont été diagnostiqués sans nouvel appel Ollama : 635 proviennent d’un désaccord entre l’analyse et la contre-expertise, 166 d’une citation impossible à confirmer dans le PDF et 2 d’un négatif de pertinence indéterminée. Parmi eux, **131 cas** où les deux modèles s’accordaient ont été confirmés par une relecture exacte de la citation dans le PDF d’origine, indépendamment revérifiée ici directement sur les fichiers PDF du corpus (120 citations textuelles confirmées sur 131 ; les 11 restantes portent sur des pages OCR ou des lignes de tableau, vérifiées par la méthode dédiée du code plutôt que par une recherche de sous-chaîne).

![Diagnostic réel des 803 cas incertains hérités](docs/screenshots/e32-recovery-diagnostic.png)

**523 nouveaux triplets** ont été construits à partir de faits explicites imprimés dans les PDF synthétiques (217 faits relus, 7 écartés faute de preuve exacte), chacun avec une citation vérifiée et un négatif de même type dont le périmètre documentaire diffère et reste distinguable. Un échantillon aléatoire de 60 de ces nouveaux triplets a été revérifié indépendamment directement sur les PDF sources : les 48 citations non issues d’OCR ou de tableau correspondent toutes au texte réel de la page.

![Reconstruction déterministe du dataset du reranker](docs/screenshots/e32-recovery-statistiques.png)

Les 143 triplets validés d’E3.2-AUTO, les 24 acceptations humaines et les frontières train/validation/test d’E3.1 sont préservés à l’identique (vérification d’égalité automatique dans le code, qui a réussi). Le lot final compte **819 triplets** (354 apprentissage, 74 validation, 391 test), zéro doublon exact, zéro quasi-doublon de question, zéro passage quasi dupliqué entre ensembles et zéro fuite, avec une couverture complète des 12 équipements. **24 des 819 triplets** ont déjà une acceptation humaine (22 ajoutés par la reprise, 2 déjà présents dans le lot préservé) ; **795 restent en attente**. `technical_experimental_ready` est vrai ; `human_gate` reste faux tant que ces 795 triplets n’ont pas reçu de décision humaine explicite.

![Contrôles documentaires et préparation expérimentale](docs/screenshots/e32-recovery-controles.png)

`datasets`, `accelerate` et leurs dépendances (overlay `eval/reranker/requirements-e33.txt`) ont été installés dans le venv existant aux côtés de `sentence-transformers` 6.2.0 déjà présent, sans lancer d’entraînement.

La suite complète compte **552 réussites, un test ignoré et zéro échec** en 277,54 s. *(Correction E3.2-CORRECTIONS : ce test ignoré n’était pas préexistant — voir ci-dessous.)* Ruff et `git diff --check` ont réussi.

![Suite pytest complète après la reprise E3.2-RECOVERY](docs/screenshots/e32-recovery-tests.png)

Les exports locaux (`dataset_verified.jsonl`, `train.jsonl`, `validation.jsonl`, `test.jsonl`, `report.json`, `manifest.json`) restent sous `exports/e32-recovery-final/`, hors Git. Voir le [rapport E3.2-RECOVERY](docs/E3_2_REPORT.md#e32-recovery--reprise-déterministe-après-interruption). La revue humaine des 795 triplets encore en attente reste à réaliser avant E3.3.

## E3.2-CORRECTIONS — Corrections finales et publication

Trois erreurs de formulation du rapport E3.2-RECOVERY sont corrigées : **24 des 819 triplets** ont déjà une acceptation humaine (22 ajoutés par la reprise, 2 déjà présents dans le lot préservé) et **795 restent en attente**, pas 819 ; le test ignoré de la suite pytest n’était **pas préexistant**.

Ce test ignoré (`test_export_and_restore_round_trip_into_scratch_db`) attendait `pg_dump`/`psql` sur le `PATH`, absents alors que PostgreSQL 18 était installé sans y figurer. `tests/conftest.py` ajoute désormais ces outils au `PATH` de la session pytest uniquement (sans toucher au `PATH` persistant de Windows, ni au test lui-même) lorsqu’ils sont introuvables. La suite complète passe de 552 à **553 réussites, zéro test ignoré et zéro échec**.

Dix nouveaux tests couvrent `eval/reranker/recovery.py` et `recovery_facts.py`, jusqu’ici sans couverture dédiée : préservation du lot E3.2-AUTO et des annotations humaines, rejet d’un test historique modifié, citation absente ou non vérifiable dans le PDF, désaccord entre les deux modèles, négatif qui pourrait lui-même répondre à la question (faux négatif), doublon de réponse sur une même édition et fuite de question entre lots. Avec ces dix tests, la suite complète compte **563 réussites, zéro test ignoré et zéro échec** en 279,65 s.

![Suite pytest complète après les corrections E3.2](docs/screenshots/e32-corrections-tests.png)

**Répartition documentée.** Le lot compte 354 triplets d’apprentissage (70 questions distinctes), 74 de validation (29 questions) et 391 de test (105 questions). Sur les 523 nouveaux triplets de la reprise, **384 (73,4 %) sont placés en test** contre 105 en apprentissage et 34 en validation : le test est presque entièrement composé de nouveaux triplets (384 sur 391).

![Répartition réelle des 819 triplets et des questions par ensemble](docs/screenshots/e32-corrections-repartition.png)

**Biais du préfixe mesuré.** Les questions des triplets source-contrastés portent un préfixe explicite « Équipement (rôle, édition vX) : ... ». En comparant l’équipement et l’édition réels du positif et du négatif (via les catalogues documentaires, pas une heuristique sur le nom de fichier), **375 des 503 triplets préfixés (74,6 %), soit 45,8 % des 819 triplets**, sont résolubles par la seule différence d’équipement ou d’édition dans le préfixe, sans lire le passage. *Correction apportée à la proposition précédente* : le préfixe est **conservé** (il porte une information documentaire légitime et 44 décisions humaines portent déjà sur les questions telles quelles) ; **E3.5 prévoira deux scores séparés**, un sur les questions préfixées et un sur une reformulation sans préfixe, pour mesurer l’effet réel du raccourci plutôt que de le supprimer à l’aveugle.

![Mesure du biais : triplets résolubles par le seul préfixe de la question](docs/screenshots/e32-corrections-biais.png)

**Extension du train, reportée après E3.3.** Le train ne couvre que 70 questions contre 105 en test. En s’appuyant sur la densité observée (~1,8 fait par fiche, ~2,4 triplets par fait), ajouter 15 à 20 nouvelles fiches synthétiques sur les équipements déjà affectés au train par E3.1 (Lagon 27, Dune 58, Cobalt 52, Mistral 68 — sans déplacer aucun équipement de test ni de validation) apporterait environ 30 à 40 faits et 70 à 100 triplets d’apprentissage supplémentaires. Non appliquée et non décidée maintenant : reportée après E3.3, selon que la validation montre ou non que ce déséquilibre limite réellement l’entraînement.

**Échantillon de revue préparé.** Un échantillon stratifié de 100 triplets (51 apprentissage, 23 validation, 26 test ; les 12 équipements représentés ; les 11 citations OCR/tableau de la reprise incluses) est prêt dans `exports/e32-corrections-sample/sample.jsonl`, sans aucune décision prise. Lancer la revue :

```powershell
.\.venv\Scripts\python.exe -m streamlit run eval/reranker/review_app.py --server.address 127.0.0.1 --server.port 8512 -- --dataset exports/e32-corrections-sample/sample.jsonl --state exports/e32-corrections-sample/review.sqlite3
```

![Échantillon de 100 triplets ouvert dans l’interface de revue](docs/screenshots/e32-corrections-revue.png)

Ruff et `git diff --check` ont réussi. Voir le [rapport E3.2-CORRECTIONS](docs/E3_2_REPORT.md#e32-corrections--corrections-finales-et-publication). La revue humaine des 795 triplets en attente reste à réaliser avant E3.3.

## E3.2-VALIDATION — Revue IA des 100, revue humaine des 20, accord mesuré

**Revue IA des 100 triplets.** Les 100 triplets de l’échantillon ont été relus réellement (question et les deux passages mélangés A/B, graine 20261231, sans script de mots-clés), puis comparés aux étiquettes réelles. **99 acceptés, 1 à corriger, 0 refusé.** Le seul cas à corriger (`e32-05d39dee502398aa7d5f336d`) présente une question qui suppose une ligne de tableau alors que le passage montré est un paragraphe de procédure ; l’ancre ne s’y retrouve que dans la légende d’une figure. Les 11 citations OCR/tableau ont été revérifiées avec les vrais outils du projet (OCR Tesseract réelle via PyMuPDF, détection de tableau `find_tables()`) : les 11 sont confirmées sur les PDF réels. Les verdicts sont figés dans `exports/e32-validation-ai-review.jsonl` (méthode `ai_review`, modèle `claude-sonnet-5`), sans écriture dans un journal humain.

**Revue humaine des 20 triplets.** Les 20 décisions (toutes « accepté ») ont été lues depuis `exports/e32-corrections-20b/review.sqlite3` sans modification ; une sauvegarde a été faite avant lecture. Ajoutées aux 24 acceptations déjà connues, le dataset compte désormais **44 triplets acceptés humainement**. Après le nettoyage décrit plus bas (819 → 813 triplets), **769 restent en attente sur 813** (813 − 44).

![Les 20 décisions de la revue humaine, interface chargée](docs/screenshots/e32-validation-interface.png)

**Accord IA/humain.** Sur les 20 triplets, 1 (`e32-04b1f514e0b6fd4b1aaaa758`) est exclu du calcul car commenté par l’assistant avant la revue humaine. Sur les **19 restants, accord de 19/19 (100 %), IC à 95 % exact (Clopper-Pearson) : 82,4 % – 100 %.** Aucun désaccord. L’échantillon est stratifié par ensemble, équipement et origine ; la répartition des 19 comparés est : 8 apprentissage / 4 validation / 7 test ; 4 lot préservé / 4 accord entre modèles / 11 nouveaux triplets ; catégories de 1 à 4 triplets chacune (IC par catégorie non calculé, trop étroit pour être informatif).

![Résultats de la revue IA, de la revue humaine et de l’accord mesuré](docs/screenshots/e32-validation-resultats.png)

**Limites.** Un seul relecteur humain. Rythme de décision inégal : 13 des 20 décisions ont été prises en 1,6 à 14,7 s chacune, entrecoupées de six pauses nettement plus longues (29,6 s ; 144,9 s ; 107,5 s ; 29,0 s ; 97,7 s ; 31,6 s) avant les décisions 2, 8, 9, 12, 13 et 20. Selon l’indication de l’utilisateur, 5 des 20 triplets ont été expliqués par une IA avant la décision humaine (1 identifié et exclu ci-dessus ; les 4 autres ne sont pas identifiés dans cette session). L’accord mesuré ne porte que sur des cas où les deux parties ont accepté : aucun désaccord ni refus n’a pu être observé pour calibrer la méthode sur un cas difficile.

**Défauts trouvés dans les 819 triplets.** La recherche du même défaut (ancre validée seulement via une légende de figure, pas par le corps du passage) a été étendue aux 296 triplets hérités (`source_anchored_hybrid_mining`) : **6 triplets au total** partagent exactement ce défaut (même question « Quelle désignation figure sur la ligne de la carte S-37 ? », même positif, 6 négatifs différents, tous en apprentissage). Aucun autre cas trouvé. Par ailleurs, le libellé interne « archive » du générateur de faits regroupe deux types différents : 8 faits d’archivage réel (séries, registres) et 5 pseudonymes de personnes fictives (dont « alias Merle-4 » et « Grive-2 »), pour 55 triplets au total (16 paires croisées entre les deux types). La catégorie exposée (`category`) de ces 55 triplets reste `documentation` dans tous les cas — aucun impact sur l’entraînement — et un échantillon vérifié directement montre que les négatifs issus de ce mélange restent difficiles (même équipement, document différent, aucune fuite). C’est une question de clarté du libellé interne, pas un défaut du dataset.

**Nouvelle version exportée.** `exports/e32-validation-final/` retire les 6 triplets défectueux (0 refus humain, 1 correction IA + 5 trouvés par la recherche) : **813 triplets** (348 apprentissage, 74 validation, 391 test), toujours au-dessus du seuil de 800. Les contrôles de doublons et de fuites sont monotones par suppression de lignes (le lot de 819 les avait tous passés à zéro ; en retirer ne peut pas en introduire) et ont été revérifiés directement : 0 doublon, 3 ensembles non vides, 12 équipements toujours couverts. L’ancienne version (`exports/e32-recovery-final/`) et les banques historiques sont conservées intactes.

**Préfixe des questions : proposition précédente annulée.** Le préfixe « Équipement (rôle, édition) » est **conservé** (il porte une information documentaire légitime et 44 décisions humaines portent déjà sur les questions telles quelles). **E3.5 prévoira deux scores séparés** : un sur les questions préfixées, un sur une reformulation sans préfixe des mêmes triplets, pour mesurer l’effet réel du préfixe plutôt que de le supprimer à l’aveugle.

**Extension du train : reportée après E3.3.** Non appliquée et non décidée : la décision dépendra uniquement des résultats de validation d’E3.3.

La suite complète compte **563 réussites, zéro test ignoré et zéro échec**. Ruff et `git diff --check` ont réussi.

![Suite pytest complète après E3.2-VALIDATION](docs/screenshots/e32-validation-tests.png)

`human_gate` reste faux : 769 triplets restent en attente de décision humaine sur 813 (813 − 44), et l’accord du professeur est attendu avant tout protocole d’annotation automatique alternatif. Voir le [rapport E3.2-VALIDATION](docs/E3_2_REPORT.md#e32-validation--revue-ia-des-100-revue-humaine-des-20-accord-mesuré).

## E3.3-CORRECTIONS — Fine-tuning gardé et baseline de classement

Le Trainer évalue et sauvegarde par époque, avec les véritables pas d’optimiseur et les mini-lots incomplets. Les probes exigent un choix explicite et de 1 à 10 pas. Le lancement complet exige un accord écrit, des décisions humaines liées au contenu exact et des données conformes au manifeste et aux partitions gelées. RankNet utilise uniquement le contraste explicite de chaque triplet.

![Tests réels de cadence, accumulation et arrêt anticipé](docs/screenshots/e33-correct-epochs.png)

Le lancement complet a été refusé avant l’ouverture du lot, avec `authorization.start_training = false`.

![Refus réel du lancement complet](docs/screenshots/e33-correct-guard.png)

Huit probes isolés sur la RTX 3060 Laptop ont testé les quatre configurations sur les mêmes exemples. Le lot 8 avec accumulation 2 atteint **60,95 exemples/s** pour **3 060 Mio réservés**. Aucun poids adapté n’a été enregistré par ces probes.

![Probes CUDA synchronisés et débits par exemple](docs/screenshots/e33-correct-gpu.png)

Sur les **29 questions de validation**, le reranker préentraîné fait passer le **MRR@10 de 0,759 à 0,897** sur les preuves connues. La mesure reste provisoire avec **479 candidats sans jugement sur 580**. Le test réservé reste hors de cette évaluation.

![Comparaison réelle des deux classements sur les candidats hybrides](docs/screenshots/e33-correct-baseline.png)

La relance intégrale a donné **593 tests réussis**, zéro échec et zéro test ignoré. Ruff et `git diff --check` ont réussi.

![Résultat réel de la suite pytest E3.3-CORRECTIONS](docs/screenshots/e33-correct-tests.png)

L’accord écrit du professeur et la validation humaine restent nécessaires. [Rapport E3.3-CORRECTIONS](docs/E3_3_CORRECTIONS_REPORT.md)

## E3.3-PRÉPARATION — Préparer l’entraînement du reranker, sans l’exécuter

**Le modèle reste non adapté à MaintiDoc.** Cette étape prépare uniquement l’entraînement ; `start_training` reste `false`, `human_gate` est inchangé, et aucun entraînement complet n’a été lancé.

**Modèle téléchargé.** `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, révision `1427fd652930e4ba29e8149678df786c240d8825` — la révision résolue par Hugging Face correspond exactement à celle demandée. Seuls les fichiers nécessaires ont été conservés (~470 Mo : poids `safetensors`, tokenizer), après suppression des variantes ONNX/OpenVINO et du doublon `pytorch_model.bin` téléchargés par défaut. Empreinte SHA-256 des poids : `5daeca2481a76b5976a2bdc32f0a78532b6716da4f8cd3ff59460ef8d2f359b4`. Les poids restent dans `models/`, hors Git.

**Longueur de contexte.** Sur les 348 triplets d’apprentissage et 74 de validation, la longueur maximale observée est de **197 tokens** (BPE du modèle), avec **0 % de troncature à 256, 384 ou 512**. 256 est conservé : c’est la plus petite des trois options proposées, donc la plus économe en mémoire, sans perte d’information sur ce lot.

**`eval/reranker/train_reranker.py`** : script gardé. Configuration versionnée et graine fixe écrites dans `config.json` ; FP16 ; accumulation de gradient ; arrêt anticipé sur la validation ; reprise depuis un point de contrôle ; sauvegarde locale uniquement ; journal JSON progressif. Pour qu’une question à nombreux négatifs ne domine pas l’apprentissage, le nombre de négatifs par question est plafonné (8 par défaut, sous-échantillonnage déterministe à graine fixe) : sur l’apprentissage, 16 triplets sur 348 sont ainsi écartés (69 questions). Le chargement **refuse explicitement tout fichier ressemblant à l’ensemble de test**, et revérifie le champ `split` de chaque triplet lu.

Un entraînement complet est refusé sans `--professor-approval` **et** sans `authorization.start_training: true` dans le profil (les deux sont nécessaires). Cette option n’a pas été utilisée pour un entraînement réel. Un essai jetable (`--max-steps` ≤ 10) contourne ces deux conditions : il sert uniquement à mesurer la mémoire GPU et à vérifier le code, jamais à produire un modèle ou une métrique retenue.

**9 nouveaux tests** avec un modèle factice minuscule (aucun téléchargement) : refus de l’ensemble de test (par nom de fichier et par contenu), refus d’un entraînement complet sans accord ou sans `start_training`, passage de l’essai jetable sans accord, plafonnement déterministe des négatifs par question, détection de fuite entre ensembles, et — en conditions réelles sur ce modèle factice — reproductibilité à graine fixe, écriture du journal JSON et de la configuration versionnée, et reprise effective depuis un point de contrôle.

![Sortie réelle de la suite pytest après E3.3-préparation](docs/screenshots/e33-prep-tests.png)

**Modèle d’origine évalué sur la validation seule (29 questions, 74 triplets).** MRR@10 = 1,0 ; nDCG@5 = 1,0 ; part des paires bien classées = 1,0 (74/74), identique sur les questions préfixées (14 questions) et naturelles (15 questions). **29 questions limitent fortement la portée de ce résultat** : un échantillon aussi petit peut atteindre un score parfait sans garantir la même séparation sur les 813 triplets ou sur des données inédites. Le modèle reste le point de contrôle générique MS MARCO, non adapté au corpus MaintiDoc.

![Résultats du modèle d’origine sur la validation seule](docs/screenshots/e33-prep-modele-origine.png)

**GPU vérifié libre** avant toute mesure : 0 Mio / 6144 Mio utilisés, 0 % d’utilisation. Seuls `dwm.exe` (compositeur Windows, négligeable) et le service Ollama (inactif, aucun modèle chargé en VRAM) apparaissaient ; rien n’a été arrêté.

**Mémoire mesurée par un essai jetable** (≤ 10 pas, copie supprimée après coup, aucun score publié) : quatre configurations à comparer sur la validation lors d’une future session, estimations de durée fondées sur les pas mesurés (hors évaluation et sauvegarde, donc des minimums) :

| Configuration | Lot effectif | Mémoire GPU mesurée | Part des 6 Go | Durée estimée (3 époques) |
| --- | ---: | ---: | ---: | ---: |
| A — conservatrice (lot 2, accumulation 8) | 16 | 3 228 Mio | 52,5 % | ≈ 6,4 min |
| B — équilibrée (lot 4, accumulation 4) | 16 | 3 728 Mio | 60,7 % | ≈ 4,9 min |
| C — rapide (lot 8, accumulation 2) | 16 | 5 064 Mio | 82,4 % | ≈ 3,0 min |
| D — grand lot effectif (lot 4, accumulation 8) | 32 | 4 132 Mio | 67,3 % | ≈ 1,2 min |

Les quatre tiennent dans les 6 Go. La configuration C laisse la plus petite marge (≈ 1,1 Go) une fois l’évaluation périodique de la validation ajoutée lors d’un vrai run ; A et B offrent la marge la plus confortable.

![Mémoire GPU mesurée par l’essai jetable, quatre configurations](docs/screenshots/e33-prep-memoire-gpu.png)

Voir le [rapport E3.3-PRÉPARATION](docs/E3_3_REPORT.md) pour le détail complet. Arrêt avant l’entraînement, comme demandé.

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
| 10 | Corpus multidocument, OCR et métadonnées    | Terminé et vérifié. [Rapport M10](docs/M10_REPORT.md#reprise-après-e25) |

## Feuille de route officielle

| Étape | Périmètre et progression |
| --- | --- |
| 1 | RAG multimodal. Partie I et corpus multidocument M10 vérifiés. |
| 2 | Orchestration agentique et MCP. [E2.1, serveur de maintenance](docs/MCP.md) · [E2.2, client et graphe explicite](docs/LANGGRAPH.md) · [E2.3, approbation humaine](docs/E2_3_REPORT.md) · [E2.4, interface Streamlit](docs/E2_4_REPORT.md) · [E2.5, validation et démonstration](docs/E2_5_REPORT.md). |
| 3 | [E3.1, référence du reranker](docs/E3_1_REPORT.md) · [E3.2-VALIDATION, 813 triplets nettoyés, 44 acceptés humainement, 769 en attente](docs/E3_2_REPORT.md#e32-validation--revue-ia-des-100-revue-humaine-des-20-accord-mesuré) · [E3.3-PRÉPARATION, script d'entraînement gardé, modèle non adapté](docs/E3_3_REPORT.md). |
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
