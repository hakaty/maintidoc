# Dataset de candidats du reranker

## Validation automatique approfondie

E3.2-AUTO utilise le lot de 900 triplets et la banque historique E3.2, chacun vérifié par empreinte. L’index de travail doit être l’index d’évaluation dédié `maintidoc_corpus_evale32fix`. La configuration `DATABASE_URL` doit pointer vers sa base isolée. Avant l’analyse, prendre une copie transactionnelle du journal SQLite et vérifier son intégrité. Le script lit cette copie seule pour rapprocher les décisions humaines des empreintes exactes des triplets. Le journal de revue reste utilisable pendant l’audit.

Depuis la racine du dépôt, exemple de commande PowerShell avec une copie locale déjà sauvegardée dans `exports/e32-auto-backup/review.sqlite3`.

```powershell
$env:CORPUS_TESSDATA = (Resolve-Path 'data/corpus/runtime/tessdata').Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\.venv\Scripts\python.exe -m eval.reranker.auto_dataset exports/e32-fix/candidates.jsonl --historical exports/e32-final/candidates.jsonl --recommendations exports/e32-final-assisted/recommendations.jsonl --state-backup exports/e32-auto-backup/review.sqlite3 --output exports/e32-auto-final --schema maintidoc_corpus_evale32fix --root exports/e32-fix-index --manifest exports/e32-fix/corpus.json --lot-manifest exports/e32-fix/manifest.json
```

Les modèles déjà installés `qwen2.5:3b` et `qwen2.5:7b-instruct-q3_K_M` exécutent respectivement l’analyse primaire et la contre-expertise via Ollama local. Les variables `E32_AUTO_MODEL` et `E32_AUTO_CHALLENGE_MODEL` configurent ces modèles. L’URL utilise la configuration Ollama du projet. Les points de reprise associent l’empreinte du modèle au prompt, aux sources et au schéma exacts. Relancer la même commande reprend les résultats valides. Utiliser un autre dossier pour une expérience indépendante. En cas de sortie invalide, le script réduit le groupe ou conserve le cas comme incertain. Le répertoire `exports` reste local.

Les ensembles d’apprentissage, de validation et de test sont séparés dans `train.jsonl`, `validation.jsonl` et `test.jsonl`. Chaque ligne garde `triplet`, `automatic` et `human`. `triplet.annotation_status` conserve son statut d’origine. Le degré de validation automatique figure dans `automatic.status` et le journal humain exact dans `human.status`. `validation_audit.jsonl` conserve tous les verdicts. Les cas refusés, incertains et à corriger ont leurs propres fichiers, avec les corrections proposées dans `repairs.jsonl`. Le manifeste vérifie les empreintes et les décomptes de chaque export.

Consulter `validation_report.json` pour les deux contrôles distincts. `technical_experimental_ready` exige un lot de 800 à 1 500 triplets, une couverture complète et les contrôles de qualité réussis. `human_gate` indique le résultat du contrôle historique des décisions humaines. Un futur protocole expérimental avec annotations automatiques reste soumis à la validation du professeur. Le [profil 6 Go](../eval/reranker/auto_experiment_profile.json) donne des paramètres de départ à tester pendant E3.3. La taille effective des lots et la mémoire d’entraînement restent à mesurer.

## Reprise déterministe E3.2-RECOVERY

`eval/reranker/recovery.py` reconstruit le lot final sans aucun nouvel appel Ollama, à partir du lot automatique E3.2-AUTO, de la sauvegarde SQLite et de faits explicites relus dans les PDF (`eval/reranker/recovery_facts_v1.txt` et l’extension équilibrée). Il préserve les 143 triplets déjà validés, les acceptations humaines et le test historique E3.1, puis ajoute les cas où les deux modèles s’accordaient (citation revérifiée dans le PDF) et de nouveaux triplets source-contrastés.

```powershell
.\.venv\Scripts\python.exe -m eval.reranker.recovery exports/e32-fix/candidates.jsonl --previous exports/e32-auto-final --historical exports/e32-final/candidates.jsonl --state-backup exports/e32-auto-backup-20261230T214050/review.sqlite3 --output exports/e32-recovery-final --schema maintidoc_corpus_evale32fix --root exports/e32-fix-index --manifest exports/e32-fix/corpus.json --lot-manifest exports/e32-fix/manifest.json
```

L’option `--development` restreint les faits aux documents hors ensemble de test, pour une itération plus rapide sans toucher au test historique. `report.json` détaille le diagnostic des cas incertains, les comptages par origine et la préparation technique ; `manifest.json` vérifie les empreintes de chaque fichier exporté et des entrées (code, corpus, extension, E3.1, index, sauvegarde humaine).

## Validation assistée par question

Depuis le dépôt, ouvrir la revue avec les 900 recommandations produites pour le lot équilibré.

```powershell
.\.venv\Scripts\python.exe -m streamlit run eval/reranker/review_app.py --server.address 127.0.0.1 --server.port 8512 -- --dataset exports/e32-fix/candidates.jsonl --state exports/e32-fix/review.sqlite3 --recommendations exports/e32-final-assisted/recommendations.jsonl
```

Dans `http://127.0.0.1:8512`, choisir **Validation groupée** et l’ensemble souhaité. Ouvrir les négatifs pour lire le texte complet. Sélectionner manuellement des lignes ou utiliser **Sélectionner les candidats recommandés**, qui coche les candidats sans décision recommandés à l’acceptation. Entrer son nom ou code, puis confirmer l’action sur la sélection. Motiver les refus et les corrections. Pour réviser une décision, resélectionner le candidat et enregistrer la nouvelle décision. **Tous les statuts** permet de revenir aux triplets déjà traités. Le passage au groupe suivant conserve la position pour la reprise.

Pour régénérer les recommandations, configurer `DATABASE_URL` pour la base d’évaluation isolée et utiliser un dossier de sortie inédit. La commande lit les décisions actuelles sans en créer. La première ouverture d’une ancienne base déclenche une sauvegarde SQLite dans le même répertoire avant la migration. Conserver le JSONL candidat, la base et sa sauvegarde hors de Git.

```powershell
$env:CORPUS_TESSDATA = (Resolve-Path 'data/corpus/runtime/tessdata').Path
.\.venv\Scripts\python.exe -m eval.reranker.prevalidate analyze exports/e32-fix/candidates.jsonl --schema maintidoc_corpus_evale32fix --root exports/e32-fix-index --manifest exports/e32-fix/corpus.json --lot-manifest exports/e32-fix/manifest.json --state exports/e32-fix/review.sqlite3 --output exports/e32-final-assisted-reproduction
.\.venv\Scripts\python.exe -m eval.reranker.prevalidate check-training exports/e32-fix/candidates.jsonl --schema maintidoc_corpus_evale32fix --root exports/e32-fix-index --manifest exports/e32-fix/corpus.json --lot-manifest exports/e32-fix/manifest.json --state exports/e32-fix/review.sqlite3
```

Le contrôle lit les décisions humaines du journal, revalide les références et ferme l’accès à la préparation tant que des candidats conservent un statut en attente ou à corriger. Après exclusion des refus, il exige 800 à 1 500 acceptations et la couverture de chaque équipement dans son ensemble et sa famille. Le menu **Exporter** fournit les recommandations, les triplets acceptés, la feuille et l’historique humains, ainsi que les statistiques.

## Revue locale du lot équilibré

Depuis la racine de MaintiDoc sous PowerShell, lancer Streamlit sur la boucle locale. Le lot utilisé pour la revue est `exports/e32-fix/candidates.jsonl`. La revue n’a besoin ni de PostgreSQL ni d’Ollama lorsque le fichier existe.

```powershell
Set-Location C:\Users\user\Desktop\maintidoc\maintidoc
.\.venv\Scripts\python.exe -m streamlit run eval/reranker/review_app.py --server.address 127.0.0.1 --server.port 8512 -- --dataset exports/e32-fix/candidates.jsonl --state exports/e32-fix/review.sqlite3
```

Ouvrir http://127.0.0.1:8512. Choisir l’ensemble et le statut dans la barre latérale. Vérifier les deux passages et leurs pages. Saisir son nom ou code de relecteur et cliquer sur **Accepter**, **Refuser** ou **Corriger**. Motiver un refus ou une correction. Le clic enregistre la décision et mémorise le prochain triplet. Pour reprendre après arrêt, relancer la même commande avec le même fichier SQLite.

Dans **Exporter**, télécharger le JSONL des triplets acceptés ou le CSV complet des décisions. Le JSONL accepté est indisponible tant que personne n’a accepté de triplet. Le CSV peut servir de trace de revue et conserver les motifs. Garder le JSONL candidat et le fichier SQLite ensemble lors de la sauvegarde. Si le contenu d’un triplet change, sa décision antérieure ne s’applique plus.

### Recréer le lot équilibré

Conserver le fichier E3.2 initial intact. Configurer une **nouvelle base PostgreSQL dédiée** dans `DATABASE_URL`, les poids BGE-M3 existants et `CORPUS_TESSDATA` si nécessaire. La restauration suivante lit l’archive M10 et ajoute seulement les nouvelles fiches. Utiliser des chemins et un schéma neufs. Dans l’exemple, l’archive à fournir est `exports/m10-final-e38adf6e12/corpus.zip`.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CORPUS_TESSDATA = (Resolve-Path 'data/corpus/runtime/tessdata').Path
python -m eval.reranker.balance_dataset --schema maintidoc_corpus_evale32fix --root exports/e32-fix-index --archive exports/m10-final-e38adf6e12/corpus.zip --initial exports/e32-final/candidates.jsonl --output exports/e32-fix
python -m eval.reranker.validate_dataset --schema maintidoc_corpus_evale32fix --root exports/e32-fix-index --manifest exports/e32-fix/corpus.json --lot-manifest exports/e32-fix/manifest.json exports/e32-fix/candidates.jsonl
```

L’interface accepte aussi le lot initial en changeant `--dataset`. Utiliser un fichier d’état distinct si la revue des deux lots doit rester séparée. La section suivante conserve les commandes de la première réalisation.

## Première réalisation

Le lot E3.2 part des 36 PDF synthétiques M10 et des équipements déjà affectés dans E3.1. Les candidats sont destinés à la revue humaine. Le fichier produit par la construction porte seulement le statut `pending`.

## Construire et contrôler

Configurer `DATABASE_URL` pour une base d’évaluation isolée, `CORPUS_TESSDATA` pour les scans et le cache local de BGE-M3. Si l’index d’évaluation existe déjà, réutiliser son schéma et sa racine. Pour le recréer dans une base isolée, restaurer une archive M10 correspondant au manifeste. Le corpus de production et l’index de la Partie I ne sont pas utilisés.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -m app.corpus --schema maintidoc_corpus_evale32 --root exports/e32-index restore exports/corpus-m10.zip
python -m eval.reranker.build_dataset --schema maintidoc_corpus_evale32 --root exports/e32-index --seed 20261226 --output exports/e32-final
python -m eval.reranker.validate_dataset --schema maintidoc_corpus_evale32 --root exports/e32-index exports/e32-final/candidates.jsonl
```

La destination de construction doit être nouvelle. Pour vérifier la reproductibilité, reconstruire dans un autre dossier avec les mêmes sources, l’index et la graine, puis comparer le SHA-256 des deux JSONL. Le manifeste local contient les empreintes du code, des questions, du corpus, des données E3.1 et de l’index, ainsi que la configuration du modèle et les comptages. Les livrables complets, les décisions humaines et les sauvegardes restent sous `exports/`, qui est ignoré par Git.

## Sources et sélection

Les [questions ancrées dans les sources](../eval/reranker/questions_v1.txt) indiquent un document, une version, une page, un type de nœud et au moins un indice de réponse. Le constructeur doit trouver un passage M10 unique contenant un des indices. Il vérifie aussi cet indice dans la page du PDF original, avec Tesseract pour les pages OCR. L’indice est une preuve textuelle courte. La revue humaine évalue si le passage permet effectivement de répondre à la question.

Les négatifs proviennent des résultats hybrides M10 calculés sur CPU, sans reformulation et avec un filtre d’équipement appliqué avant la sélection. Le plafond est de 48 candidats par signal de récupération et neuf négatifs par question. Les rangs du dataset reflètent le meilleur score observé par élément, avec départage à graine fixe. Un seul négatif est conservé par couple édition/page pour une question.

Une référence positive, un passage de sa même édition, un passage contenant un indice de réponse ou un passage presque identique au positif est écarté. Le fichier local `possible_false_negatives.json` conserve les références qui méritent une relecture. Les descriptions identiques ou quasi identiques traversant les ensembles sont mises en quarantaine. Les instructions détectées dans les données ne participent pas au minage. Ces filtres écartent des cas connus et laissent à la revue humaine les équivalences de sens et les négatifs insuffisamment difficiles.

La réserve train est Silex 70, la validation Brume 90 et le test Azur 40, Azur 42, Nectar 41 et Nectar 43. Toutes les révisions suivent leur équipement. Les deux sources de chaque triplet appartiennent à son ensemble. Le fichier d’annotation de référence E3.1 est confirmé par son empreinte. Même dans le test, les candidats E3.2 restent de nouvelles annotations et peuvent traiter de passages déjà étudiés en E3.1. La limite du corpus empêche la cible 70/15/15 et la couverture des deux familles dans chaque ensemble.

La pression de simulation, le débit de maquette, les alarmes, les procédures fictives, les tableaux, les figures et les pages OCR sont couverts. La température, la lubrification et les procédures de sécurité opérationnelles sont absentes des exemples faute de sources adaptées dans ce corpus pédagogique.

## Schéma JSONL

| Champs | Contenu |
| --- | --- |
| `triplet_id`, `question` | Identifiant stable dérivé de la question normalisée et des deux références, puis question en français. |
| `positive_text`, `negative_text` | Texte intégral des deux nœuds M10. |
| `positive_document_id`, `positive_document_version`, `positive_page`, `positive_element_id` | Référence complète du positif. La page est numérotée à partir de 1. |
| `negative_document_id`, `negative_document_version`, `negative_page`, `negative_element_id` | Référence complète du négatif. |
| `equipment_family`, `equipment_group_id`, `category`, `split` | Métadonnées du positif et ensemble documentaire. |
| `negative_type`, `negative_rank`, `negative_reason` | Type, rang hybride et motif de sélection du négatif. |
| `answer_anchors` | Indices de la réponse vérifiés dans le nœud et le PDF. |
| `annotation_method`, `annotation_status` | Méthode de minage et statut de la revue. |

## Revue humaine

```powershell
python -m eval.reranker.review_dataset export exports/e32-final/candidates.jsonl --output exports/e32-final/review.csv
python -m eval.reranker.review_dataset preview exports/e32-final/candidates.jsonl --id ID_DU_TRIPLET --output exports/e32-final/review.html
python -m eval.reranker.review_dataset import exports/e32-final/candidates.jsonl exports/e32-final/review.csv --schema maintidoc_corpus_evale32 --root exports/e32-index --output exports/e32-final/reviewed.jsonl
```

La feuille CSV affiche les passages, les pages, le motif et les indices. Ouvrir `review.html` pour lire un exemple côte à côte. Modifier seulement les colonnes `decision`, `reviewer` et `note` dans la feuille CSV. Utiliser `pending`, `accepted`, `rejected` ou `needs_correction`. Pour une décision, identifier le relecteur et motiver un refus ou une demande de correction. Accepter lorsque le positif répond réellement et que le négatif ressemble à une réponse plausible tout en étant incorrect ou insuffisant. Une correction de source ou de question repart du fichier d’annotation et exige une nouvelle revue sur le candidat corrigé.

L’import contrôle chaque identifiant, les références, les colonnes en lecture seule et l’empreinte de l’exemple exact. La feuille locale conserve le nom ou le code déclaré et la note du relecteur. L’import écrit un nouveau JSONL après la validation du corpus et des groupes. Une deuxième exécution avec la même destination ne remplace pas les décisions existantes.

```powershell
python -m eval.reranker.review_dataset check-training exports/e32-final/candidates.jsonl exports/e32-final/review.csv --schema maintidoc_corpus_evale32 --root exports/e32-index
```

Ce contrôle exige que chaque candidat soit décidé et que les exemples retenus soient acceptés. Les refus motivés sont écartés et 800 à 1 500 acceptations restent nécessaires. La commande vérifie cette condition de revue. Elle ne démarre aucun entraînement.
