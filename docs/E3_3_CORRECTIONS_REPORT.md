# E3.3-CORRECTIONS — Garde-fous et classement de référence

La reprise part de f2ed7edf766aa41baf499e3d31af749be057674d. Le profil du modèle préentraîné est resté à autorisation désactivée. Les opérations sur les données réelles ont utilisé les fichiers train et validation autorisés, leurs manifestes et l’index PostgreSQL d’évaluation. Le classement et les benchmarks n’utilisent aucune annotation du test réservé. Les seuls poids modifiés dans les probes l’ont été en mémoire dans des processus indépendants.

## Sept corrections

| Problème | Correction et preuve |
| --- | --- |
| Intervalles exprimés en mini-lots | Stratégies d’évaluation et de sauvegarde par époque avec Transformers 5.22.1. Le Trainer compte les mini-lots réels par processus et effectue la mise à jour du dernier groupe d’accumulation, même incomplet. |
| Probe implicite, zéro et valeurs négatives | Option explicite --probe et entier strict de 1 à 10. Refus des probes avec reprise ou en plusieurs processus. La sortie est isolée et sans export de poids. |
| Contrôle d’autorisation incomplet | start_training doit être explicitement vrai. L’accord écrit doit exister et correspondre à l’empreinte du profil. Contrôle humain obligatoire, manifeste et empreintes comparés, et éditions, équipements, documents et passages contrôlés avant l’entraînement. |
| Reprise silencieuse | --resume exige un checkpoint complet et un contrat de compatibilité du modèle, de la révision, des données, du loss, de la configuration et des bibliothèques. L’état Trainer, les poids, l’optimiseur, le scheduler et l’aléatoire sont vérifiés par empreinte. L’état du scaler est requis en FP16. |
| Faux négatifs inter-exemples | RankNetLoss compare uniquement le positif au négatif explicite de la même question. Le constructeur de mini-lots exclut les questions identiques ou quasi identiques, les positifs partagés et les passages négatifs qui figurent comme positifs ailleurs dans le mini-lot. |
| Durées GPU non comparables | Deux processus distincts par configuration, même sélection de train et même ordre. Débits calculés sur les mêmes exemples et jetons, échauffement mesuré séparément, synchronisation CUDA et comptage des mises à jour FP16 effectuées. |
| Baseline par paires saturée | Classement des vrais résultats hybrides M10 sur les 29 questions de validation prédéfinies. Comparaison du même top 20 avant et après passage du point de contrôle préentraîné. Les candidats unjudged restent sans étiquette. |

### Trainer et intégrité humaine

Sentence Transformers 6.2.0 expose le paramètre eval_strategy. Au lancement complet, eval_strategy=epoch, save_strategy=epoch, load_best_model_at_end=true, metric_for_best_model=eval_loss, greater_is_better=false, patience=3 par défaut. La durée nominale est de trois époques. Le profil inchangé demande le lot 2, accumulation 8, FP16 et longueur maximale 256. Le Trainer est responsable du calendrier par époque et du découpage distribué. L’exécution distribuée n’a pas été mesurée.

Sur les données fictives, les deux tests d’intégration présentent cinq triplets, trois mini-lots de tailles 2, 2 et 1, et une patience de 1. Avec accumulation 1, l’évaluation survient aux pas 3 et 6 et le meilleur checkpoint est le 3. Avec accumulation 2, elle survient aux pas 2 et 4 et le meilleur checkpoint est le 2. Dans les deux cas, deux époques suffisent à déclencher le vrai arrêt anticipé. Une perte de validation constante impose une trajectoire vérifiable au test.

Le contrôle humain relie l’identifiant au digest du contenu. Il déduplique les écritures répétées et ne lit des journaux SQLite que les décisions dont les identifiants et empreintes appartiennent au périmètre autorisé. Les statuts exportés et les recommandations IA ne constituent pas une preuve d’acceptation. Un inventaire de revue indépendant, épinglé et lié au manifeste, pourra attester les identifiants et empreintes du lot réservé sans transmettre son contenu au Trainer. Aucun inventaire réservé n’a été obtenu ou utilisé pendant cette intervention.

L’outil vérifie l’existence et l’intégrité du document d’accord. L’identité de son auteur et la portée de l’accord restent à confirmer humainement. Le regroupement de questions équivalentes utilise la normalisation et les suites de mots. RankNet garde les comparaisons indépendantes entre exemples même si une paraphrase échappe à ce contrôle.

Les deux journaux consultés en lecture seule confirment 32 acceptations appariées sur les 348 triplets d’apprentissage et 4 sur les 74 de validation. Les 44 acceptations et 769 en attente rapportées pour le lot complet de 813 restent des chiffres historiques. Le contrôle de lancement réel a échoué immédiatement parce que start_training est faux. Aucun accord écrit du professeur n’est disponible.

Les anciens tests de Trainer sur modèle miniature gardent leurs assertions sur la reproductibilité, les journaux et la reprise. Leurs fixtures utilisent des partitions distinctes et un document d’accord fictif isolé. Le contrôle humain est testé séparément avec des journaux SQLite factices, notamment 799 et 800 entrées distinctes. Aucun document d’accord réel n’a été créé.

## Probes sur la RTX 3060 Laptop de 6 Go

Chaque configuration a été lancée dans deux processus, sur les mêmes 32 exemples de chauffe et 64 exemples mesurés. Les deux phases contiennent respectivement 7 986 et 16 429 jetons non rembourrés sur les paires question-passage, avec max_length=256. A, B et C effectuent 6 mises à jour, dont 2 de chauffe. D en effectue 3, dont 1 de chauffe. Aucun OOM ni saut de mise à jour FP16 n’a été constaté. Les temps par mini-lot couvrent les passes avant et arrière synchronisées. Les temps par pas incluent l’optimiseur.

| Profil, lot / accumulation | Ex./s | Jetons/s | s/mini-lot | s/pas | Pic alloué / réservé (Mio) | Époque estimée (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, 2 / 8 | 18,82 | 4 830 | 0,10 | 0,85 | 2 547 / 2 782 | 17,67 |
| B, 4 / 4 | 35,75 | 9 177 | 0,10 | 0,45 | 2 557 / 2 846 | 9,29 |
| C, 8 / 2 | 60,95 | 15 645 | 0,11 | 0,26 | 2 587 / 3 060 | 5,45 |
| D, 4 / 8 | 36,65 | 9 409 | 0,11 | 0,88 | 2 553 / 2 850 | 9,11 |

Les débits sont les médianes des deux répétitions et les pics les maxima des deux phases. Les temps d’échauffement sont enregistrés par répétition. L’estimation d’époque extrapole le débit des 64 exemples mesurés à 332 triplets. Elle exclut chargement, validation et checkpoints. Les vrais lots de C comporteraient 13 mini-lots incomplets sur 48, soit 24 pas pour une époque. Les comptes A, B et D sont respectivement 166/21, 83/21 et 83/11 mini-lots/pas. Des lots incomplets et les E/S de checkpoints peuvent augmenter ces durées.

C est le premier réglage matériel à vérifier si l’entraînement devient autorisé. B garde davantage de marge mémoire et la même taille de lot effectif de 16. B et D affichent des débits proches, avec un lot effectif de 32 pour D dont l’effet sur la qualité demeure à mesurer. Les anciennes estimations B/D sont remplacées par ces mesures RankNet. Le profil reste inchangé. [Mesures agrégées et empreintes](../eval/reranker/e33_observed_v1.json)

## Classement sur les candidats hybrides réels

Le plan fige l’ensemble des 29 questions du split validation, le top 20, la recherche hybride M10 avec BGE-M3, les types de texte, lignes de tableau et descriptions d’image, le filtrage PostgreSQL sur Brume 90, Opale 31 et Quartz 83 et l’absence de reformulation. Les références et empreintes PDF sont contrôlées dans le schéma isolé. Chaque candidat rendu conserve son rang et son score initial. Les positifs connus et les négatifs explicites proviennent des annotations de validation existantes, après comparaison du texte et de la référence avec l’index. Une absence de jugement conserve la valeur null. La comparaison donne du crédit uniquement aux preuves annotées, en gardant les rangs de la liste complète.

| Mesure sur preuves connues | Hybride | Hybride + reranker préentraîné |
| --- | ---: | ---: |
| Recall@5 | 0,9310 | 0,9655 |
| Recall@10 | 1,0000 | 1,0000 |
| Recall@20 | 1,0000 | 1,0000 |
| MRR@10 | 0,7586 | 0,8966 |
| nDCG@5 | 0,7937 | 0,9101 |
| nDCG@10 | 0,8182 | 0,9224 |
| Première position pertinente connue | 18/29 | 24/29 |

Le MRR s’améliore sur 9 questions, recule sur 1 et reste égal sur 19. La différence moyenne de MRR est +0,1379, avec un intervalle bootstrap apparié à 95 % de +0,0287 à +0,2500 sur les preuves disponibles. Le reclassement sur GPU a pris 43,5 ms en médiane et 60,0 ms au p95, après chauffe, pour un pic de 483 Mio alloués et 524 Mio réservés. Le temps de récupération et le chargement du modèle sont séparés de cette mesure.

L’hybride a récupéré toutes les preuves connues dans le top 20. Ses deux manques à cinq relèvent du rang initial. Le reclassement en récupère un dans les cinq premiers et dégrade le rang de 1 à 3 pour un tableau Brume 90. Le gain moyen de MRR est +0,167 sur les 24 questions de pompes et nul sur les 5 de compresseurs. Les cinq questions d’alarme restent stables. Les trois questions de tableaux donnent un delta moyen de −0,222. Il y a 28 occurrences de candidats OCR, mais aucun résultat distinct fiable pour des questions exigeant l’OCR, plusieurs preuves ou la comparaison de révisions. Les 29 questions ont chacune une seule preuve positive annotée.

**Mesure provisoire.** Sur 580 occurrences de candidats, 101 sont jugées, dont 8 par un humain, et 479 restent sans jugement. Parmi les cinq premières positions, 94 occurrences sont sans jugement dans chaque classement. La couverture permet de mesurer le rang des preuves connues. Elle ne permet pas d’estimer le rappel de toutes les preuves réellement pertinentes ni de donner un verdict sur chaque distracteur lexical ou sémantique. La marge observée justifie une évaluation plus complète d’un éventuel fine-tuning. Elle ne garantit aucun gain par adaptation sur du contenu inédit.

### Reproduction locale

Les résultats détaillés sont dans exports/e33-corrections/ranking/ranking.json, le plan dans manifest.json au même emplacement. Les huit timings individuels restent dans exports/e33-corrections/probes/. Configurer DATABASE_URL sur la base isolée historique avant la mesure de classement.

~~~powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\.venv\Scripts\python.exe -m eval.reranker.ranking_validation --schema maintidoc_corpus_evale32fix --root exports/e32-fix-index --output exports/e33-corrections/ranking-reproduction
.\.venv\Scripts\python.exe -m eval.reranker.benchmark_gpu --probe --configuration C --output exports/e33-corrections/probes/c-reproduction
~~~

## Tests et clôture

La suite définitive compte **593 réussites, zéro échec et zéro test ignoré** en 397,01 s, contre 572 réussites avant la correction. Ruff et git diff --check réussissent. La première exécution a rencontré un échec historique à l’ouverture concurrente de deux sessions MCP, avant la création de ticket. La relance ciblée a réussi, puis la suite intégrale a réussi avec OMP_NUM_THREADS=2. Le test et le code MCP sont inchangés. L’avertissement de dépréciation de fitz reste présent.

Les empreintes du profil, des deux journaux humains et des poids préentraînés ont été contrôlées. Les 60 captures précédentes sont conservées avec cinq nouvelles preuves dans le README. Le détail des mesures et des jugements de validation reste local. Les agrégats et les empreintes de reproduction sont versionnés.

Aucun entraînement complet lancé. authorization.start_training est toujours false. L’accord écrit épinglé, les acceptations humaines requises et la revue des jugements manquants restent les conditions avant entraînement.
