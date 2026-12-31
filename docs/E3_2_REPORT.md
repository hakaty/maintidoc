# E3.2 — Dataset candidat et revue humaine

**E3.2 — PARTIELLEMENT TERMINÉE.** Le dataset nettoyé compte 813 triplets vérifiés et prêts, dont 44 déjà acceptés humainement ; la revue humaine des 775 restants reste à faire avant E3.3.

## E3.2-VALIDATION — Revue IA des 100, revue humaine des 20, accord mesuré

Reprise à partir du commit `1a5707ab03990dfd097834733f9e06f8d7f80a95`, en conservant la modification non commitée de ce rapport (section « Limites du calcul d’accord IA/humain », conservée ci-dessous).

### Revue IA des 100 triplets

Les 100 triplets de `exports/e32-corrections-sample/sample.jsonl` ont été relus un par un : question et passages positif/négatif présentés mélangés en A/B (graine fixe documentée 20261231, voir `exports/e32-validation-ab-swaps.json` et `exports/e32-validation-blind.jsonl`), sans script de correspondance de mots-clés. Le jugement (quel passage répond) a ensuite été comparé à l’étiquette réelle.

**Résultat : 99 acceptés, 1 à corriger, 0 refusé.**

Le cas à corriger, `e32-05d39dee502398aa7d5f336d` (« Quelle désignation figure sur la ligne de la carte S-37 ? »), présente un passage positif qui est un paragraphe de procédure, pas le tableau que la question suppose. L’ancre « Fenêtre quadrillée » n’y figure que dans la légende d’une figure (« Figure 1 - Fenêtre quadrillée sur SILEX70 »), sans phrase reliant explicitement cette désignation à « la ligne de la carte S-37 ». Vérification PDF : la vraie ligne clé/valeur (« Carte S-37 / Fenêtre quadrillée ») existe réellement sur la même page, mais dans un élément de tableau distinct, absent du `positive_text` montré.

Les 11 citations OCR/tableau identifiées en E3.2-RECOVERY ont été revérifiées avec les vrais outils du projet plutôt qu’une recherche de sous-chaîne : OCR Tesseract réelle via `pymupdf.Page.get_textpage_ocr` (les 9 citations Silex 70/Fennec-8) et détection de tableau réelle via `find_tables()` (les 2 citations Brume 90). **Les 11 sont confirmées.**

Les verdicts sont figés dans `exports/e32-validation-ai-review.jsonl` : `triplet_id`, `method: "ai_review"`, `model: "claude-sonnet-5"`, `verdict`, `motif`, `citation`. Aucune écriture dans un journal de décision humaine.

### Revue humaine des 20 triplets

Le journal `exports/e32-corrections-20b/review.sqlite3` a d’abord été vérifié en lecture seule (20 décisions sur 20 triplets distincts) puis sauvegardé intact dans `exports/e32-corrections-20b-backup-20261231T010212/` avant toute lecture du détail. Les 20 décisions sont **toutes « accepté »**, 0 refus, 0 correction.

Ajoutées aux 24 acceptations déjà connues du dataset (sans chevauchement constaté), le total passe à **44 triplets acceptés humainement sur 819** avant nettoyage (775 restent en attente).

![Les 20 décisions de la revue humaine, interface chargée](screenshots/e32-validation-interface.png)

### Accord IA/humain

Sur les 20 triplets, `e32-04b1f514e0b6fd4b1aaaa758` est exclu (commenté par l’assistant avant la revue humaine — voir la section « Limites du calcul d’accord IA/humain » ci-dessous). Sur les **19 restants : accord 19/19 (100 %)**, intervalle de confiance à 95 % exact (Clopper-Pearson) **82,4 % – 100 %**. Aucun désaccord à lister.

Répartition des 19 triplets comparés (l’échantillon de 100 est stratifié par ensemble, équipement et origine ; celui des 20 l’est également) :

| Dimension | Détail |
| --- | --- |
| Ensemble | 8 apprentissage · 4 validation · 7 test |
| Origine | 4 lot E3.2-AUTO préservé · 4 accord entre modèles · 11 nouveaux triplets (faits PDF) |
| Catégorie | ocr 2 · technical 1 · procedure 2 · documentation 4 · pressure 2 · symptom 2 · alarm 2 · figure 4 |

Les cellules de catégorie vont de 1 à 4 triplets : un intervalle de confiance par catégorie serait trop large pour être informatif (ex. n=1 → [2,5 % ; 100 %]) et n’a donc pas été calculé séparément.

![Résultats de la revue IA, de la revue humaine et de l’accord mesuré](screenshots/e32-validation-resultats.png)

### Limites

- **Un seul relecteur humain** (l’utilisateur) sur les 20 triplets.
- **Rythme de décision inégal** : les 7 premières décisions ont été prises en 1,6 à 6,3 s chacune (hors un premier délai de 29,6 s), signe d’une revue rapide sur ce sous-groupe ; deux pauses de 107,5 s et 144,9 s séparent les décisions 7 à 9, puis le rythme redevient rapide (1,8 à 5,2 s) pour les décisions 9 à 12 avant de ralentir à nouveau. Les décisions prises en quelques secondes laissent peu de temps pour une relecture complète des deux passages.
- **5 des 20 triplets expliqués par une IA avant la décision humaine**, selon l’indication de l’utilisateur. Un seul est identifié dans cette session (`e32-04b1f514e0b6fd4b1aaaa758`, exclu du calcul d’accord) ; les 4 autres ne sont pas identifiés ici.
- **Aucun désaccord observé** : les 19 triplets comparés sont tous acceptés des deux côtés. L’accord de 100 % ne couvre donc que des cas faciles pour les deux parties ; il ne dit rien de la capacité de l’IA ou de l’humain à détecter un vrai défaut (le seul défaut trouvé dans l’échantillon, `e32-05d39dee502398aa7d5f336d`, n’était pas dans le tirage des 20 humains).

### Défauts trouvés dans les 819 triplets

La recherche du même défaut que `e32-05d39dee502398aa7d5f336d` (ancre validée seulement par une légende de figure, pas par le corps du texte) a été étendue aux 296 triplets hérités (`annotation_method: source_anchored_hybrid_mining`). **6 triplets au total** partagent exactement ce défaut : même question (« Quelle désignation figure sur la ligne de la carte S-37 ? »), même positif (`compressors_procedure_silex70`, page 1, même élément), 6 négatifs différents, tous en apprentissage. Aucun autre cas trouvé parmi les 296 ; les 69 autres triplets `category: table` issus des nouveaux faits (`source_fact_contrast`) n’en présentent aucun, car leur constructeur exige que l’élément positif soit réellement de type table (`kind == "table_row"`).

Par ailleurs, le libellé interne `slot: "archive"` du générateur de faits (`recovery_facts_v1.txt`) mélange deux types de faits distincts : des faits d’archivage réel (séries, registres, classeurs — 8 valeurs) et des pseudonymes de personnes fictives (« alias Merle-4 », « Grive-2 », « alias Fennec-8 », « alias Loutre-7 », « Castor-3 » — 5 valeurs). Au total **55 triplets** utilisent ce libellé, dont **16 paires croisées** (positif d’un type, négatif de l’autre) et 12 paires alias-alias. La `category` réellement exposée dans le Triplet reste `documentation` pour les 55 (le libellé `archive` n’apparaît que dans les statistiques internes du générateur, pas dans le dataset) : aucun impact sur l’entraînement. Un triplet de ce lot a été lu durant la revue IA des 100 (`e32-94688d3f278261398b372aca`, positif « tableau du classeur », négatif « alias Merle-4 ») et confirmé solide : même équipement, document différent, aucune fuite de réponse. C’est une question de clarté du libellé interne du générateur, pas un défaut du dataset.

### Nouvelle version exportée

`exports/e32-validation-final/` retire les 6 triplets défectueux de `exports/e32-recovery-final/dataset_verified.jsonl` (0 refus humain, 1 correction IA directe + 5 trouvés par la recherche dédiée) et fusionne les 20 décisions humaines réelles dans le champ `human` :

| Mesure | Avant (819) | Après (813) |
| --- | ---: | ---: |
| Apprentissage | 354 | 348 |
| Validation | 74 | 74 |
| Test | 391 | 391 |
| Acceptés humainement | 24 | 44 |

**813 > 800** : le lot reste dans la fourchette requise. Les contrôles de doublons, quasi-doublons et fuites entre ensembles sont monotones par suppression de lignes — le lot de 819 les avait tous passés à zéro, et en retirer des lignes ne peut pas introduire une nouvelle violation de ces contrôles par paires. Revérifié directement : 0 identifiant dupliqué, 0 triplet `(question, positif, négatif)` dupliqué, les 3 ensembles restent non vides, les 12 équipements restent tous représentés. L’ancienne version (`exports/e32-recovery-final/`) et les banques historiques (`exports/e32-final/`, E3.1) sont conservées intactes et non modifiées.

### Corrections des propositions précédentes

**Préfixe des questions : proposition de retrait annulée.** Le préfixe « Équipement (rôle, édition vX) : » est **conservé** dans le dataset. Il porte une information documentaire légitime, et 44 décisions humaines portent déjà sur les questions telles quelles — le retirer changerait leur nature sans certitude de bénéfice. **E3.5 prévoira deux scores séparés** (questions préfixées / reformulation sans préfixe des mêmes triplets) pour mesurer l’effet réel du préfixe avant d’envisager de le retirer.

**Extension du train : reportée après E3.3.** Non appliquée et non décidée maintenant. La décision dépendra uniquement des résultats de validation obtenus en E3.3, pas d’une décision anticipée sur la seule disproportion de questions train/test.

### Tests et publication

La suite complète compte **563 réussites, zéro test ignoré et zéro échec**. Ruff et `git diff --check` ont réussi.

![Suite pytest complète après E3.2-VALIDATION](screenshots/e32-validation-tests.png)

### Conditions restantes avant E3.3

- Revue humaine des 775 triplets encore en attente (sur le lot nettoyé de 813).
- Décision sur les deux corrections proposées (score séparé préfixé/naturel en E3.5, extension du train après E3.3) une fois la validation disponible.
- Accord du professeur avant tout protocole d’annotation automatique alternatif, et mesure de la mémoire d’entraînement réelle sur le GPU de 6 Go.

## E3.2-CORRECTIONS — Corrections finales et publication

Reprise à partir du commit `8012cd7275ade67b65c7524a1f239f1c350d5e04`, sans modifier le dataset exporté ni les tests existants.

### Corrections de formulation

Le rapport et le README d’E3.2-RECOVERY affirmaient qu’aucun des 819 triplets n’avait de décision humaine. C’est inexact : **24 triplets (22 ajoutés par la reprise, 2 déjà présents dans le lot préservé) ont déjà une acceptation humaine** ; **795 restent en attente**. Toutes les occurrences ont été corrigées dans le README et dans ce rapport.

Le rapport affirmait aussi que le test ignoré de la suite pytest était préexistant. C’est également inexact : E3.2-AUTO comptait 553 réussites et zéro ignoré. Voir ci-dessous la cause réelle et sa correction.

### Le test ignoré n’était pas préexistant

`tests/test_export_import.py::test_export_and_restore_round_trip_into_scratch_db` passe par un `pg_dump`/`psql` réel en TCP direct (jamais `docker compose exec`, cf. le commentaire M7.5 dans `scripts/export_index.py`) suivi d’une restauration via `docker compose exec -T db psql`. Sur ce poste, PostgreSQL 18 est installé (`C:\Program Files\PostgreSQL\18\bin`) mais son dossier `bin` n’était pas sur le `PATH` : `pg_dump` levait `WinError 2` (exécutable introuvable), d’où le `pytest.skip` sur ce test précis.

`tests/conftest.py` ajoute désormais ce dossier au `PATH` du **processus pytest uniquement**, et seulement si `pg_dump` est introuvable sur le `PATH` existant — jamais de modification du `PATH` persistant de Windows, et le test lui-même n’a pas été touché. Avec cette correction, le test passe réellement (restauration dans une base `maintidoc_import_test` jetable, jamais la base `maintidoc`) :

```
tests/test_export_import.py::test_export_and_restore_round_trip_into_scratch_db PASSED
```

La suite complète passe de 552 à **553 réussites, zéro test ignoré, zéro échec**.

### Dix nouveaux tests pour recovery.py et recovery_facts.py

`eval/reranker/recovery.py` et `recovery_facts.py` (568 lignes à eux deux) n’avaient aucune couverture dédiée. `tests/test_reranker_recovery.py` ajoute :

| Test | Scénario couvert |
| --- | --- |
| `test_quote_state_flags_missing_or_unverifiable_citation` | Citation absente, hors du passage extrait, absente du PDF réel, ou ne couvrant aucun indice de réponse |
| `test_diagnose_aggregates_uncertain_causes_without_calling_models` | Agrégation du diagnostic sans appel Ollama |
| `test_restore_agreements_requires_both_models_to_agree_and_a_confirmed_quote` | Désaccord entre les deux modèles → cas exclu ; accord → cas restauré |
| `test_restore_agreements_never_touches_protected_test_split` | Le test historique n’est jamais candidat à la restauration automatique |
| `test_confirmed_quote_rejects_missing_or_unsupported_citation` | Seed absent, indice non concordant, citation non attestée dans le PDF |
| `test_distinguishable_rejects_a_candidate_that_could_itself_answer_the_question` | Faux négatif : un candidat qui mentionne la réponse positive est rejeté |
| `test_pairs_drops_duplicate_answers_and_cross_split_question_leaks` | Doublon de réponse sur une même édition écarté ; question déjà utilisée ailleurs écartée (fuite) |
| `test_same_answer_requires_comparable_length_and_shared_wording` | Comparaison de réponses courtes/longues |
| `test_build_result_preserves_prior_lot_and_human_acceptance` | Bout en bout : préservation du lot E3.2-AUTO et des acceptations humaines |
| `test_build_result_rejects_a_mutated_historical_test_triplet` | Bout en bout : `ValueError("Le test historique a été modifié.")` si le test historique diffère |

Les deux derniers tests appellent réellement `recovery.build_result()` avec un corpus synthétique construit en mémoire (PDF réels générés par PyMuPDF, `load_review_corpus` substitué pour éviter une dépendance PostgreSQL), plutôt que de dupliquer la condition de garde. Ruff et `git diff --check` passent sur ce fichier ; aucun test existant n’a été modifié.

### Répartition et biais documentés

Le lot compte 354 triplets d’apprentissage (70 questions distinctes), 74 de validation (29 questions) et 391 de test (105 questions), 204 questions distinctes au total. Sur les 523 nouveaux triplets source-contrastés de la reprise, **384 (73,4 %) sont placés en test**, 105 en apprentissage, 34 en validation — le test est presque entièrement composé de nouveaux triplets (384 des 391).

![Répartition réelle des 819 triplets et des questions par ensemble](screenshots/e32-corrections-repartition.png)

Mesure indépendante du biais du préfixe de question (« Équipement (rôle, édition vX) : ... ») : en comparant, via les catalogues documentaires (pas une heuristique sur le nom de fichier), l’équipement et l’édition réels du positif et du négatif de chaque triplet préfixé, **375 des 503 triplets préfixés (74,6 %), soit 45,8 % des 819 triplets**, sont résolubles par la seule différence d’équipement ou d’édition dans le préfixe — sans lire le contenu du passage. Les 128 restants partagent le même équipement et la même édition entre positif et négatif et exigent la lecture du passage.

![Mesure du biais : triplets résolubles par le seul préfixe de la question](screenshots/e32-corrections-biais.png)

**Correction de la proposition précédente : le préfixe est conservé.** E3.2-CORRECTIONS proposait de retirer le préfixe « Équipement (rôle, édition vX) : » du texte de la question. Cette proposition est annulée : le préfixe reste tel quel dans le dataset. Il porte une information documentaire légitime (équipement, rôle du document, édition) que la revue humaine et un futur usage du reranker peuvent vouloir exploiter ; le retirer changerait la nature des questions déjà acceptées par 44 décisions humaines sans certitude que cela améliore l'entraînement. À la place, **E3.5 prévoira deux scores séparés** : un score sur les questions telles quelles (préfixées) et un score sur une reformulation sans préfixe des mêmes triplets, pour mesurer explicitement l'écart de performance attribuable au raccourci du préfixe plutôt que de le supprimer à l'aveugle avant d'avoir mesuré son effet réel.

**Extension du train, reportée après E3.3.** Le train ne couvre que 70 questions distinctes contre 105 en test, et reçoit la plus petite part des nouveaux triplets (105 sur 523). En s’appuyant sur la densité observée dans `recovery_facts_v1.txt` (69 éditions pour environ 127 faits, soit ~1,8 fait par fiche, et 217 faits pour 523 triplets, soit ~2,4 triplets par fait), ajouter 15 à 20 nouvelles fiches synthétiques sur les équipements déjà affectés au train par la partition E3.1 (Lagon 27, Dune 58 pour les pompes ; Cobalt 52, Mistral 68 pour les compresseurs), sans déplacer aucun équipement de test ou de validation, apporterait environ 30 à 40 faits et 70 à 100 triplets d’apprentissage supplémentaires. Cette extension n'est **pas appliquée et pas décidée maintenant** : elle est reportée après E3.3, et sa mise en œuvre dépendra uniquement des résultats de validation obtenus en E3.3 (si le déséquilibre train/test s'avère réellement limitant pour l'entraînement), pas d'une décision anticipée sur la seule disproportion de questions.

### Échantillon de 100 triplets préparé pour la revue

Un échantillon stratifié et déterministe (sans tirage aléatoire) de 100 triplets a été construit depuis `exports/e32-recovery-final/dataset_verified.jsonl` : 51 apprentissage, 23 validation, 26 test ; les 12 équipements représentés ; répartition par origine (15 lot E3.2-AUTO préservé, 5 acceptations humaines, 20 accords entre modèles dont **les 11 citations OCR ou tableau** identifiées en E3.2-RECOVERY, 60 nouveaux triplets source-contrastés). Fichiers : `exports/e32-corrections-sample/sample.jsonl` (triplets seuls, format attendu par l’interface) et `manifest.json` (composition). Aucune décision n’a été prise sur l’échantillon.

```powershell
.\.venv\Scripts\python.exe -m streamlit run eval/reranker/review_app.py --server.address 127.0.0.1 --server.port 8512 -- --dataset exports/e32-corrections-sample/sample.jsonl --state exports/e32-corrections-sample/review.sqlite3
```

L’ouverture réelle de l’interface sur cet échantillon confirme 100 triplets en attente et zéro décision, et s’ouvre sur la première citation OCR forcée dans l’échantillon.

![Échantillon de 100 triplets ouvert dans l’interface de revue](screenshots/e32-corrections-revue.png)

### Tests et publication

Avec le correctif d’environnement et les dix nouveaux tests, la suite complète compte **563 réussites, zéro test ignoré et zéro échec** en 279,65 s. Ruff et `git diff --check` ont réussi.

![Suite pytest complète après les corrections E3.2](screenshots/e32-corrections-tests.png)

### Limites du calcul d’accord IA/humain

Lors de la revue d’un second tirage de 20 triplets (`exports/e32-corrections-20b/`, graine 20261231), l’assistant a commenté le contenu du triplet `e32-04b1f514e0b6fd4b1aaaa758` avant que la revue humaine de ce triplet n’ait lieu. Ce commentaire rend le verdict de l’assistant non indépendant de la décision humaine sur ce cas précis. **Ce triplet est exclu de tout calcul d’accord entre la revue IA et la revue humaine** (voir `excluded_from_ai_human_agreement` dans `exports/e32-corrections-20b/manifest.json`) ; sa décision humaine reste conservée dans le dataset. Toute mesure d’accord IA/humain sur ce tirage doit se limiter aux 19 autres triplets.

### Conditions restantes avant E3.3

- Revue humaine des 795 triplets en attente (l’échantillon de 100 préparé ici peut servir de point de départ).
- Décision sur les deux corrections proposées (préfixe de question, extension du train) avant de les appliquer.
- Mesure de la mémoire d’entraînement réelle sur le GPU de 6 Go.

## E3.2-RECOVERY — Reprise déterministe après interruption

La reprise part de `518ccedbdd0038b2a6b7955ebc70758493e97622`, où le travail précédent s’était arrêté faute de quota avant tout commit. Les fichiers non suivis (`recovery.py`, `recovery_facts.py`, `recovery_facts_v1.txt`, `requirements-e33.txt`, `AGENTS.md`) et le diff en cours sur `dataset_schema.py` ont été sauvegardés dans `exports/e32-recovery-source-backup-20261230T230826/` avec une copie du journal SQLite actif (`exports/e32-auto-backup-20261230T214050/review.sqlite3`), sans `git reset`, `checkout`, `restore`, `stash` ni `clean`. L’examen a montré que le script `recovery.py` et ses six exports (`exports/e32-recovery-final/`) étaient déjà complets et déterministes ; le travail a repris sur cette base sans relancer de calcul depuis zéro.

### Diagnostic des cas incertains

Les 803 cas incertains hérités (empreinte SHA-256 vérifiée) se répartissent ainsi, sans nouvel appel Ollama :

| Cause | Occurrences |
| --- | ---: |
| Désaccord entre l’analyse et la contre-expertise | 635 |
| Citation ou indice impossible à confirmer dans le PDF | 166 |
| Pertinence du négatif indéterminée | 2 |

717 cas sont des candidats d’origine et 86 des réparations proposées. Les désaccords de négatif impliquant un verdict « facile » représentent 431 cas sur les 1 243 comparaisons primaire/contre-expertise disponibles.

### Vérification indépendante des 131 cas récupérés par accord des deux modèles

Les 131 cas où les deux passages (analyse et contre-expertise) s’accordaient sur un positif confirmé et un négatif difficile ont été revérifiés ici indépendamment, en dehors du pipeline qui les a produits : lecture directe des fichiers PDF du corpus synthétique sur disque (`exports/e32-fix-index/documents/`) avec PyMuPDF, sans passer par la base PostgreSQL d’évaluation (dont le schéma `maintidoc_corpus_evale32fix` n’existait plus au moment de la reprise). Sur les 131 citations vérifiées (`verified_quote`), **120 correspondent littéralement au texte réel extrait de la page du PDF**. Les 11 restantes portent sur des pages scannées (OCR) ou des lignes de tableau représentées en interne sous la forme `clé||valeur` : une recherche de sous-chaîne littérale ne s’y applique pas, et leur vérification réelle utilise l’extraction Tesseract ou la détection de table déjà exercée par `SourceAudit` au moment de la construction. Un échantillon aléatoire de 60 des 523 nouveaux triplets a reçu le même contrôle : les 48 citations non-OCR et non-tabulaires correspondent toutes au texte réel du PDF.

Toutes les empreintes SHA-256 déclarées dans `exports/e32-recovery-final/manifest.json` ont été recalculées et correspondent aux fichiers exportés.

### Construction des nouveaux triplets

217 faits ont été relus dans les PDF synthétiques (74 train, 36 validation, 107 test), dont 7 écartés faute de preuve exacte. Ils produisent **523 nouveaux triplets** (105 apprentissage, 34 validation, 384 test) à partir de 142 questions distinctes dont 132 nouvelles, chacun avec une citation exacte et un négatif de même type (code, état, figure, procédure, symptôme, tableau…) dont le périmètre documentaire (équipement, édition, rôle) diffère et reste distinguable sans fuite de réponse. Les points de reprise Ollama existants n’ont pas été relancés : `ollama_calls = 0`.

| Origine du triplet conservé | Nombre |
| --- | ---: |
| Lot automatique E3.2-AUTO préservé à l’identique | 143 |
| Accepté humainement, hors lot préservé | 22 |
| Accord des deux modèles, citation PDF relue | 131 |
| Nouveau triplet issu d’un fait explicite du PDF | 523 |
| **Total** | **819** |

Les 143 triplets E3.2-AUTO, les 24 acceptations humaines (22 distinctes du lot préservé) et les frontières train/validation/test d’E3.1 sont protégés par un contrôle d’égalité automatique dans le code : toute divergence sur un triplet historique de test aurait interrompu l’export avec une erreur explicite. Aucune interruption de ce type ne s’est produite.

![Diagnostic réel des 803 cas incertains hérités](screenshots/e32-recovery-diagnostic.png)

![Reconstruction déterministe du dataset du reranker](screenshots/e32-recovery-statistiques.png)

### Contrôles de qualité et préparation

| Contrôle sur le lot final (819 triplets) | Résultat |
| --- | ---: |
| Doublons exacts | 0 |
| Questions quasi dupliquées | 0 |
| Passages quasi dupliqués entre ensembles | 0 |
| Fuites entre ensembles | 0 |
| Couverture des 12 équipements | Complète |
| `technical_experimental_ready` | Vrai |
| `human_gate.passed` | Faux (24/819 triplets déjà acceptés humainement, 795 en attente) |
| `final_protocol_ready` | Faux |

Une vérification indépendante en dehors du pipeline (identifiants, triplets `(question, positif, négatif)` complets, couverture par équipement) confirme ces décomptes : 819 identifiants uniques, zéro triplet `(question, positif, négatif)` réellement dupliqué, et les 12 groupes d’équipement tous représentés. Le lot reste dans la fourchette demandée de 800 à 1 500 triplets sans assouplissement des critères de vérification.

![Contrôles documentaires et préparation expérimentale](screenshots/e32-recovery-controles.png)

### Préparation du matériel pour E3.3

L’overlay `eval/reranker/requirements-e33.txt` (`datasets==4.8.5`, `accelerate==1.16.0`, `dill`, `fsspec==2026.2.0`, `huggingface-hub==1.33.0`, `multiprocess`) a été installé dans le venv existant. `sentence-transformers` 6.2.0 et le build CUDA de PyTorch déjà présents restent inchangés. Aucun entraînement n’a été lancé.

### Tests et publication

La suite complète passe à **552 réussites, 1 test ignoré et zéro échec** en 277,54 s (contre 553 réussites avant, soit la même volumétrie de tests ; aucun test existant n’a été modifié). *(Correction E3.2-CORRECTIONS : ce test n’était pas préexistant — voir la section dédiée.)* Ruff et `git diff --check` ont réussi.

![Suite pytest complète après la reprise E3.2-RECOVERY](screenshots/e32-recovery-tests.png)

Les exports complets (`dataset_verified.jsonl`, `human_reviewed.jsonl`, `new_source_verified.jsonl`, `quote_recovered.jsonl`, `prior_auto_preserved.jsonl`, `train.jsonl`, `validation.jsonl`, `test.jsonl`, `report.json`, `manifest.json`) restent sous `exports/e32-recovery-final/`, hors Git. Le README ajoute les quatre nouvelles captures de cette étape aux 46 précédentes.

### Conditions restantes avant E3.3

- Revue humaine explicite des 795 triplets encore en attente (ou du sous-ensemble retenu) via l’interface locale de revue, pour satisfaire `human_gate` et `final_protocol_ready`.
- Décision du professeur si un protocole d’annotation automatique alternatif (sans revue humaine intégrale) doit être adopté pour l’entraînement expérimental.
- Mesure de la mémoire d’entraînement réelle et de la taille de lot effective sur le GPU de 6 Go avant de lancer E3.3.

## E3.2-AUTO — Audit approfondi des annotations

La reprise part de `1c028ff98fe4104f9d6771846234a46cdd80ada0`. Les fichiers de référence E3.1, la banque E3.2 de 1 076 candidats incluant 891 candidats test, le lot de 900 candidats, le manifeste du corpus et les recommandations précédentes ont été copiés dans une sauvegarde locale avec empreintes. La sauvegarde transactionnelle SQLite contenait **37 écritures d’acceptation humaine pour 24 triplets distincts**. L’audit lit la copie de revue en lecture seule et conserve les annotations humaines à part. Le contrôle final a retrouvé les 37 écritures d’origine dans le journal actif.

Les contrôles déterministes vérifient les PDF et leurs empreintes, les versions, pages et éléments, les passages indexés, les familles, les modèles et les frontières E3.1. Le texte est relu depuis les PDF, en appliquant l’OCR local aux pages dont le passage est issu d’un scan. Pour deux tableaux dont la géométrie ne suffisait pas à identifier toutes les cellules, la lecture contiguë de l’en-tête et de la ligne dans la page PDF confirme leur contenu. Les extraits issus de tableaux dont la vérification nécessite la couche texte sont envoyés en contre-expertise.

L’analyse sémantique utilise Qwen2.5 3B et une contre-expertise avec Qwen2.5 7B quantifié, déjà présents dans Ollama local. Le second passage dispose des pages originales, suit une consigne distincte et ne voit pas les premiers verdicts. Une preuve positive doit être citée dans le passage et confirmée dans le PDF. Un négatif retenu doit présenter une confusion plausible sans apporter la réponse. Les sorties à la cardinalité ou aux valeurs invalides sont relancées en plus petits lots ou laissées en attente. La contre-expertise initiale sur 3B confondait régulièrement le texte du négatif avec le contexte de sa page. Le protocole final impose explicitement la distinction et utilise un second modèle. Un désaccord entre les deux analyses du protocole final laisse le cas incertain. Les résultats demeurent des annotations automatiques et nécessitent une revue ou l’acceptation explicite du protocole alternatif.

Les réparations peuvent remplacer un positif par un extrait vérifié de la même édition, ou un négatif par un vrai résultat de la recherche hybride de son propre ensemble. Un candidat modifié reçoit un nouvel identifiant et garde sa référence au candidat initial. Les exemples test historiques restent figés, et les essais sur le lot test ne servent pas à choisir les corrections d’apprentissage. Les exports locaux séparent les verdicts automatiques, les statuts humains et les trois ensembles. [Commandes et formats](RERANKER_DATASET.md#validation-automatique-approfondie)

### Résultats mesurés et préparation

Les 900 candidats initiaux passent les contrôles déterministes et ont reçu une sortie structurée d’Ollama. La contre-expertise a produit 801 sorties valides sur 801 cas sélectionnés. Sur les 200 cas déjà signalés en E3.2-FINAL, 18 sont acceptés automatiquement, 7 refusés et 175 restent incertains. Les 123 nouveaux candidats testés en réparation se répartissent en 111 remplacements de négatif et 12 de positif. Douze remplacements de négatif ont passé les deux analyses et les contrôles de source. Les 12 remplacements de positif restent incertains.

| Verdict | Candidats d’origine | Réparations proposées | Total |
| --- | ---: | ---: | ---: |
| Acceptés automatiquement | 131 | 12 | 143 |
| Refusés automatiquement | 52 | 25 | 77 |
| Incertains | 717 | 86 | 803 |

Parmi les 803 incertains, 635 présentent un désaccord entre modèles, 166 ont une citation ou un indice impossible à confirmer dans le PDF, et 2 gardent un négatif de pertinence indéterminée. Deux des 24 triplets acceptés par un humain figurent aussi dans le lot automatique. Les autres acceptations humaines restent enregistrées dans le journal et dans l’audit de provenance.

| Ensemble exporté | Triplets | Part |
| --- | ---: | ---: |
| Apprentissage | 122 | 85,31 % |
| Validation | 14 | 9,79 % |
| Test automatique | 7 | 4,90 % |
| Total | 143 | 100 % |

L’export couvre **33 questions**, **41 triplets de pompes** et **102 de compresseurs**. Le contrôle sur l’export a vérifié les références et relevé zéro fuite, doublon exact, question quasi dupliquée ou passage quasi dupliqué entre ensembles. Le sous-ensemble de test automatique conserve les triplets historiques retenus à l’identique. Il manque **Nectar 43** dans ce sous-ensemble, et la répartition 70/15/15 reste hors d’atteinte sur les candidats confirmés. Les exports locaux ont été relus et leurs empreintes comparées au manifeste.

**Préparation expérimentale bloquée.** Le lot confirmé compte 143 triplets sur les 800 requis, soit un écart de 657. Il reste à résoudre des cas incertains ou à trouver d’autres candidats distincts et sourcés, puis à rétablir la couverture. Le contrôle humain est également bloqué. Un protocole d’annotation automatique alternatif nécessiterait l’accord du professeur, en plus d’un dataset satisfaisant les contrôles techniques.

### Préparation du matériel

Python 3.11.9, PyTorch `2.14.1+cu126`, CUDA 12.6 et Sentence Transformers 6.2.0 ont été vérifiés. La RTX 3060 Laptop expose **6 144 Mio** et a exécuté un produit matriciel FP16 sur CUDA. `CrossEncoder` s’importe. Les paquets `datasets` et `accelerate` sont absents de cet environnement. Le [profil expérimental](../eval/reranker/auto_experiment_profile.json) fixe la révision du reranker, une longueur de 256, un lot de départ de 2 et une accumulation de 8 en FP16. Ces valeurs sont une configuration de départ. La mémoire d’entraînement et les poids du reranker restent à vérifier. Aucun téléchargement de poids supplémentaire ni entraînement lancé.

### Tests et publication

La suite complète passe de **540 à 553 réussites**, zéro échec et zéro test ignoré, en 476,28 s. L’avertissement de dépréciation de `fitz` était déjà présent. Ruff et `git diff --check` ont réussi. Les 13 nouveaux cas couvrent notamment la validation du schéma Ollama, l’ancrage dans le PDF, la gestion des faux négatifs et des désaccords, les réparations, la séparation, le journal humain et les exports. Le contrôle historique a refusé l’entraînement sur la sauvegarde SQLite réelle. Le README conserve les 41 captures précédentes et affiche les cinq preuves de cette étape.

## E3.2-FINAL — Revue assistée par question

Le commit de départ `6f3b1c5623c0b55ef669aadf18f23d0b4ca65916` fournit le lot de 900 candidats et ses 50 éditions synthétiques. L’analyse conserve son SHA-256 `d703fb03ccc13c30e7d991dcf65c1d6ed74acb228d8909d1593b0f154122e054`, les 630 triplets d’apprentissage, 135 de validation et 135 de test, ainsi que leurs identifiants. La base locale contenait déjà **8 acceptations humaines**. Une sauvegarde SQLite contrôlée a précédé l’ajout des champs de traçabilité. Le journal conserve les décisions existantes et ajoute une nouvelle entrée à chaque révision. Les entrées historiques sont indiquées comme individuelles. Le champ groupe des entrées historiques reste vide.

| Contrôle sur le lot réel | Nombre |
| --- | ---: |
| Triplets analysés | 900 |
| Questions et groupes | 200 |
| Recommandés à accepter | 700 |
| Recommandés à refuser | 3 |
| Cas à examiner | 197 |
| Acceptations humaines déjà enregistrées au début de la vérification | 8 |
| Acceptations humaines manquantes pour atteindre 800 | 792 |
| Groupes encore à vérifier au début de la vérification | 200 |

Les règles utilisent l’index PostgreSQL isolé, les éditions et modèles enregistrés, le texte indexé et les indices relus dans les pages PDF, y compris par OCR. Elles examinent le rang hybride et les termes de la question pour estimer la difficulté du négatif. Elles signalent les indices partagés, les révisions proches et les similarités fortes. Cette analyse déterministe s’exécute localement sans appel Ollama. Les recommandations accompagnent le jugement humain. La correspondance lexicale peut laisser passer une paraphrase ou une contradiction de sens.

Le regroupement repose sur l’ensemble, le texte exact de la question et la référence et le texte exacts du positif. La sélection assistée coche les candidats recommandés encore sans décision. La lecture intégrale d’un négatif est accessible depuis sa ligne. Le clic sur une action de revue enregistre toutes les lignes sélectionnées en une transaction SQLite. La navigation et les décisions survivent au redémarrage. Un CSV d’historique garde la date UTC, le relecteur déclaré, le motif et le mode, avec l’identifiant de groupe pour les nouvelles décisions. Tabulation et Espace permettent d’utiliser les contrôles natifs au clavier.

Les exports séparent les recommandations JSONL/CSV, les triplets acceptés JSONL, la feuille et l’historique humains CSV et les statistiques JSON. Le contrôle d’entraînement fondé sur SQLite a refusé le lot réel, car des décisions restent en attente. Il impose aussi 800 à 1 500 acceptations et vérifie la présence de tous les ensembles et la couverture des familles et des équipements après les refus. À la date de la mesure, seuls des triplets d’apprentissage avaient été acceptés. Aucun entraînement lancé. [Commandes de revue et de contrôle](RERANKER_DATASET.md#validation-assistée-par-question)

**Vérifications finales.** La suite complète passe de 534 à **540 réussites** en 292,45 s, sans échec ni test ignoré, avec l’avertissement historique de `fitz`. Une première exécution sans accès Docker a échoué sur le test historique de restauration. Les exécutions intégrales avec l’accès Docker et PostgreSQL 16.15 ont réussi sans modifier le test. Les 31 tests ciblés de revue et de dataset, Ruff et `git diff --check` ont réussi. Dans Chrome, l’interface sur le port 8512 a exporté les 900 recommandations. Sur une copie SQLite, après redémarrage du serveur, Chrome a repris le groupe enregistré. Appuyer sur Entrée dans le champ relecteur n’a écrit aucune décision. La sélection et le refus groupé sont également exercés par les tests Streamlit sur des données temporaires. Les cinq captures du README s’ajoutent aux 36 précédentes.

## Équilibrage et revue locale

La reprise part du commit `4ce66dcde5a7fe5b0e15e60dba4a82d6971eddfe`. Le lot initial contenait 95 triplets train, 90 validation et 891 test, soit 8,8 %, 8,4 % et 82,8 %. Les blocs E3.1 réservent quatre équipements et leurs révisions au test, alors qu’un seul équipement était destiné à chaque autre ensemble. Garder les 891 exemples de test dans un lot à 15 % demanderait 5 940 triplets, au-delà du plafond de 1 500. Réduire seulement le test en gardant le train initial produirait un lot bien en dessous du volume demandé.

La solution combine une extension synthétique et un lot de revue distinct. Dans une nouvelle base, les 36 éditions M10 ont été restaurées puis complétées par 14 fiches. Le résultat compte 50 éditions pour 48 identifiants documentaires. Lagon 27 et Dune 58 sont des pompes d’apprentissage. Cobalt 52 et Mistral 68 sont des compresseurs d’apprentissage. Opale 31 et Quartz 83 couvrent respectivement les pompes et les compresseurs en validation. Les 62 nouvelles questions ont été rédigées à partir de faits imprimés dans ces fiches. Les références, valeurs et procédures de lecture sont fictives, pour des maquettes. [Sources de l’extension](../eval/reranker/extension_v1.txt)

| Ensemble | Avant | Lot actif | Questions distinctes | Pompes | Compresseurs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apprentissage | 95 | 630 | 70 | 225 | 405 |
| Validation | 90 | 135 | 31 | 90 | 45 |
| Test | 891 | 135 | 99 | 68 | 67 |
| Total | 1 076 | 900 | 200 | 383 | 517 |

Le minage a produit 630 candidats d’apprentissage et 274 de validation. Une sélection à graine fixe alterne équipements et questions avant de prendre des négatifs supplémentaires. Elle retient 135 candidats de validation et 135 des 891 candidats test originaux. Le lot actif atteint **70/15/15**. Le test actif couvre les 99 questions de la réserve E3.2. Les 891 candidats historiques, le jeu E3.1 et ses 16 questions test restent inchangés. Les scores de classement n’ont pas servi à choisir le sous-ensemble test et aucun équipement test n’a été déplacé.

Les **900 triplets** passent les contrôles de référence, de texte, de doublons et de séparation. Le minage train et validation a exclu 94 faux négatifs possibles. Les contrôles de similitude n’attestent pas à eux seuls que les négatifs restants sont incorrects. [Manifeste du lot équilibré](../eval/reranker/balance_manifest_v1.json)

L’interface Streamlit locale présente la question, les passages et leurs références, la note et les actions **Accepter**, **Refuser**, **Corriger**. Elle écrit une décision explicite, l’identité déclarée et l’empreinte du triplet dans un journal SQLite. Le curseur est conservé pour la reprise. L’export JSONL contient uniquement les acceptés. Le CSV conserve les décisions, leurs auteurs déclarés et les motifs. [Commandes de lancement](RERANKER_DATASET.md#revue-locale-du-lot-équilibré)

**Vérifications**. La suite complète passe de 528 à **534 tests réussis**, sans échec ni test ignoré, en 330,06 s. L’avertissement de dépréciation de `fitz` était déjà présent. Ruff et `git diff --check` réussissent. Les tests de l’interface exercent les trois décisions sur des données temporaires. Dans Chrome, sur le lot réel, la navigation a repris au deuxième triplet après redémarrage de Streamlit. Le CSV téléchargé contient les 900 statuts en attente et la base de revue ne contient aucune décision. Les deux captures de cette session s’ajoutent aux 34 précédentes dans le README.

**Revue humaine restante**. Le lot actif compte **900 en attente et zéro accepté, refusé ou à corriger**. Chaque positif et négatif doit être vérifié sur sa source avant la décision. Il faut atteindre 800 à 1 500 acceptations humaines avant l’entraînement. La revue des 900 candidats peut laisser le total sous 800 après refus ou corrections.

## Première réalisation d’E3.2

## Départ et préservation

Le dépôt a démarré sur `d39db186739c2f4f0ce498276196423d089dada9`, synchronisé avec `origin/main`. Les consignes locales, le cahier des charges, les rapports M10 et E3.1 et le README ont été relus. Le travail se limite aux outils et aux données d’évaluation. Les textes et les vecteurs proviennent de l’index synthétique d’évaluation déjà restauré pour E3.1. Le jeu de référence E3.1 garde son empreinte. Les documents, le comportement du RAG, Streamlit, les tickets, les données MCP et les sauvegardes ont été préservés. Les sept archives historiques ont passé leur contrôle CRC et l’archive M10 garde l’empreinte relevée en E3.1.

## Méthode

Les 138 questions sont rédigées à partir des sources par l’assistant. Chaque question est liée à un passage et à des indices de réponse contrôlés dans le PDF et l’index. Une question peut fournir plusieurs triplets ayant des négatifs distincts. Le générateur n’en garde qu’un par page et par édition. Les négatifs sont proposés à partir de la recherche hybride M10 dans le seul groupe auquel appartient le positif. La graine est 20261226.

Un résultat qui contient un indice connu de la réponse, provient de la même édition ou ressemble trop au positif est écarté en tant que faux négatif potentiel. Quatre descriptions génériques de page étaient identiques entre ensembles et ont été mises en quarantaine. Le contrôle vérifie aussi les répétitions de question et les quasi-doublons textuels. Il ne peut pas trancher toutes les équivalences de sens. La feuille de revue permet d’accepter, refuser ou demander une correction sur le contenu exact de chaque triplet.

## Contraintes documentaires

Les frontières E3.1 demeurent prioritaires. Le train couvre Silex 70 dans les compresseurs, la validation couvre Brume 90 dans les pompes et le test conserve Azur 40, Azur 42, Nectar 41 et Nectar 43. Le corpus actuel ne permet pas d’atteindre 70/15/15 ni d’avoir les deux familles en train et en validation avec ces frontières. Le nombre total d’exemples couvre plusieurs ensembles. Il ne correspond pas au nombre d’exemples disponibles pour l’apprentissage.

Le corpus décrit des scénarios de classe. Le jeu traite notamment du débit, de la pression simulée, des repères, des figures, des tableaux, des procédures sur maquette et des pages OCR. La température, la lubrification et les consignes de sécurité opérationnelles n’ont pas de sources adaptées à ces questions.

## Résultats constatés

| Ensemble | Questions | Triplets | Part | Familles du positif |
| --- | ---: | ---: | ---: | --- |
| Train | 20 | 95 | 8,8 % | 95 compresseurs |
| Validation | 19 | 90 | 8,4 % | 90 pompes |
| Test | 99 | 891 | 82,8 % | 459 pompes et 432 compresseurs |
| Total | 138 | 1 076 | 100 % | 549 pompes et 527 compresseurs |

Les 1 076 candidats ont passé les contrôles automatiques de source, page, texte, unicité et appartenance aux ensembles. Aucun doublon exact, quasi-doublon de question, passage quasi dupliqué entre ensembles ou fuite n’a subsisté dans le lot. Le minage a écarté 323 paires comme faux négatifs possibles et conservé leurs références dans une file locale de revue. Il a aussi écarté 44 occurrences de candidats contenant une instruction détectée dans les données.

Deux constructions réelles ont produit le même SHA-256 JSONL, `3eb89dd8f2a8e59404f3db5204513d5d272220e257a9be2005ff14b42bad02ca`. Une vérification indépendante a relu le JSONL à partir de l’index. Le modèle déjà disponible BGE-M3 a été utilisé sur CPU avec 116 nœuds admissibles avant les exclusions. [Manifeste de reproduction](../eval/reranker/manifest_v1.json)

| Catégorie | Triplets |
| --- | ---: |
| Documentation | 227 |
| Tableaux | 277 |
| Figures | 204 |
| Symptômes | 108 |
| Procédures | 97 |
| Caractéristiques techniques | 69 |
| Révisions | 45 |
| Pression | 18 |
| OCR | 17 |
| Débit | 9 |
| Alarmes | 5 |

| Type de négatif candidat | Triplets |
| --- | ---: |
| Autre modèle de la même famille | 319 |
| Autre document du même équipement | 270 |
| Autre famille | 221 |
| Tableau apparenté | 198 |
| Légende ou passage OCR apparenté | 53 |
| Autre révision du même document | 15 |

## Livraison

Les scripts de schéma, construction, minage, validation et revue, les questions et le manifeste ont été ajoutés dans `eval/reranker/`. Les cas de test dédiés sont dans `tests/test_reranker_dataset.py`. Le README intègre les preuves de la construction. Le JSONL, la feuille CSV, la file de faux négatifs possibles et les journaux détaillés restent sous `exports/e32-final/`. [Guide de reproduction et de revue](RERANKER_DATASET.md)

L’aller-retour réel de la feuille CSV a produit un JSONL identique aux candidats. Le contrôle de préparation a rejeté ce lot en raison des décisions en attente. Les décisions acceptées, refusées et à corriger ont été exercées uniquement sur des exemples de test.

## Tests et preuves

La suite complète de référence a donné 509 réussites, zéro échec et zéro test ignoré en 589,43 s. La suite finale compte **528 réussites, zéro échec et zéro test ignoré en 608,02 s**. Les 19 cas supplémentaires couvrent le schéma, les références et les extraits, les fuites, la reproductibilité, le CSV et le refus des décisions en attente. Les deux passages signalent le même avertissement de dépréciation de `fitz`. Ruff et `git diff --check` ont réussi.

Six captures réelles montrent le journal de construction, les statistiques, un triplet, l’aperçu de revue, les contrôles de fuite et le résultat pytest. Le README affiche directement les 34 images en conservant les 28 précédentes.

## Validation humaine restante

Le fichier compte **1 076 en attente, zéro accepté, zéro refusé et zéro à corriger**. La personne chargée de la revue doit vérifier chaque question, son positif et son négatif avec les pages citées, puis inscrire sa décision dans la feuille CSV. Les corrections demandées devront être retravaillées et soumises à une nouvelle revue. Les refus sont exclus du lot retenu. Il faut obtenir 800 à 1 500 triplets acceptés avant tout entraînement et étoffer la réserve d’apprentissage avec des équipements autorisés disjoints du test si la couverture actuelle est insuffisante.

## Checklist de conformité

- [x] Jeu E3.1, corpus M10, données et pipeline de production préservés.
- [x] 800 à 1 500 triplets candidats reproductibles avec leurs sources et un CSV de revue.
- [x] Contrôles de provenance, de répartition, de doublons, de quasi-doublons et de faux négatifs potentiels.
- [x] Import et export de la revue vérifiés, avec refus des exemples en attente au contrôle de préparation.
- [x] Suite complète, lint et six preuves de démonstration.
- [ ] Revue humaine et obtention de 800 à 1 500 triplets acceptés.
