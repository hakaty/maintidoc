# E3.3-PRÉPARATION — Préparer l'entraînement du reranker

La [vérification E3.3-CORRECTIONS](E3_3_CORRECTIONS_REPORT.md) corrige la cadence d’évaluation, le contrôle des probes, les autorisations, la reprise et la construction des mini-lots. Ses mesures GPU normalisées par exemple remplacent les extrapolations ci-dessous. La mesure historique par paires reste documentée et une baseline sur candidats réellement récupérés la complète.

**IMPORTANT : le modèle reste non adapté à MaintiDoc.** Cette étape prépare uniquement l'entraînement : code gardé, données vérifiées, mémoire mesurée. `authorization.start_training` reste `false` dans `eval/reranker/auto_experiment_profile.json`, `human_gate` est inchangé, et **aucun entraînement complet n'a été lancé**. Les résultats ci-dessous décrivent le point de contrôle générique MS MARCO tel quel, avant tout réglage fin.

Reprise à partir du commit `b335d0495cbe260e46a0256ee96a161a1abd22a1`.

## A. Corrections

`813 − 44 = 769` triplets en attente dans le lot actuel (`exports/e32-validation-final/`), pas 775. Toutes les occurrences dans le README et `docs/E3_2_REPORT.md` ont été corrigées. Le rythme des 20 premières décisions humaines est désormais décrit de façon identique dans les deux documents : 13 des 20 décisions prises en 1,6 à 14,7 s chacune, entrecoupées de six pauses plus longues (29,6 s ; 144,9 s ; 107,5 s ; 29,0 s ; 97,7 s ; 31,6 s) avant les décisions 2, 8, 9, 12, 13 et 20.

`eval/reranker/auto_experiment_profile.json` pointe désormais vers `exports/e32-validation-final/` (le lot nettoyé de 813 triplets) au lieu de `exports/e32-auto-final/`. Les autres garde-fous (`honor_existing_human_gate`, `alternative_annotation_protocol_requires_professor_approval`, et surtout `start_training: false`) sont inchangés.

## B. Modèle et données

### Modèle téléchargé et vérifié

`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, révision demandée `1427fd652930e4ba29e8149678df786c240d8825`. Vérification faite via `huggingface_hub.HfApi().model_info(..., revision=...)` : le SHA résolu par le Hub correspond exactement à la révision demandée (le nom du dossier `snapshots/` local est lui-même ce SHA). Le téléchargement initial a ramené par défaut toutes les variantes de poids (`pytorch_model.bin`, ONNX en six formats, OpenVINO), soit plusieurs gigaoctets ; **seuls les fichiers nécessaires ont été conservés** (`model.safetensors`, `config.json`, tokenizer) pour revenir à l'empreinte annoncée d'environ 471 Mo. Empreinte SHA-256 de `model.safetensors` : `5daeca2481a76b5976a2bdc32f0a78532b6716da4f8cd3ff59460ef8d2f359b4`. Les poids restent dans `models/`, qui est exclu de Git par `.gitignore`.

### Chargement train/validation uniquement

`eval/reranker/train_reranker.py::load_split` refuse tout fichier dont le nom ressemble à l'ensemble de test (`test.jsonl`, ou tout nom contenant le mot « test ») avant même de l'ouvrir, puis revérifie le champ `triplet.split` de chaque ligne lue — un fichier renommé mais contenant des lignes `split: "test"` est également refusé. Chaque fichier chargé est comparé à l'empreinte SHA-256 enregistrée dans `exports/e32-validation-final/manifest.json`. `check_no_cross_split_leak` vérifie qu'aucun `triplet_id` ni aucune question ne sont partagés entre apprentissage et validation : **0 fuite** sur le lot réel (348 triplets d'apprentissage, 74 de validation).

### Longueur de contexte

Mesure réelle avec le tokenizer du modèle, sur les 348 triplets d'apprentissage et 74 de validation (paire question + passage, positif et négatif) :

| Ensemble | n (paires) | p50 | p90 | p95 | p99 | max | Troncature à 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Apprentissage | 696 | 125 | 156 | 173 | 188 | 196 | 0,0 % |
| Validation | 148 | 114 | 181 | 184 | 195 | 197 | 0,0 % |

Aucune troncature à 256, 384 ou 512 tokens. **256 est retenu** : la plus petite des trois options proposées, donc la plus économe en mémoire et en temps de calcul, sans aucune perte d'information sur ce lot.

## C. Code

### `eval/reranker/train_reranker.py`

- **Configuration versionnée** : `TrainConfig` (dataclass), `schema_version` inclus, écrite dans `<output>/config.json` avant tout entraînement.
- **Graine fixe** : `set_all_seeds()` couvre `random`, `numpy`, `torch` (CPU et CUDA).
- **FP16** : activé si `experimental_training_profile.precision == "fp16"` et un GPU est disponible.
- **Accumulation de gradient** : `gradient_accumulation_steps` du profil, transmis tel quel à `CrossEncoderTrainingArguments`.
- **Arrêt anticipé sur la validation** : `EarlyStoppingCallback` (bibliothèque `transformers`) sur `eval_loss`, avec `load_best_model_at_end=True`.
- **Reprise** : `--resume <dossier>` passé à `trainer.train(resume_from_checkpoint=...)`.
- **Sauvegarde locale uniquement** : `output_dir` local, aucun `push_to_hub`.
- **Journal JSON** : `JsonJournalCallback` écrit progressivement `<output>/journal.json` à chaque étape de log et d'évaluation.
- **Négatifs dominants** : `cap_negatives_per_question` plafonne déterministiquement (graine fixe, tri par `triplet_id` puis mélange) le nombre de négatifs par question avant l'entraînement — seule l'étape d'apprentissage est concernée, la validation garde sa distribution complète pour une évaluation honnête. Sur le lot réel (plafond 8) : 69 questions, 332 triplets conservés, **16 écartés**.

### Garde d'approbation

Un entraînement complet (`--max-steps` absent ou > 10) est refusé si `authorization.start_training` n'est pas `true` **dans le profil**, ou si `--professor-approval` n'est pas fourni avec une référence écrite — les deux conditions sont nécessaires, indépendamment l'une de l'autre. Un essai jetable (`--max-steps` ≤ 10) contourne les deux : il n'a d'autre but que de vérifier le code et de mesurer la mémoire GPU, jamais de produire un modèle ou un score retenu. **`--professor-approval` n'a été utilisé que dans les tests unitaires sur un modèle factice** ; aucun entraînement réel n'a été lancé avec cette option.

### Tests (`tests/test_reranker_train.py`, 9 cas)

Un modèle factice minuscule (BERT à 1 couche, vocabulaire de 205 tokens, poids aléatoires) est construit et sauvegardé localement dans chaque test — **aucun téléchargement réseau**. Cas couverts : refus de lecture d'un fichier nommé comme le test ; refus de lignes `split: "test"` dans un fichier autrement nommé ; refus d'un entraînement complet sans accord ni `start_training` (les deux combinaisons incomplètes sont testées séparément) ; passage de l'essai jetable sans aucune des deux conditions ; plafonnement déterministe et reproductible des négatifs dominants ; détection d'une fuite de question entre ensembles ; puis, en conditions réelles sur ce modèle factice (CPU, quelques secondes) : reproductibilité exacte des pertes journalisées à graine fixe sur deux exécutions indépendantes, écriture de la configuration versionnée et du journal JSON, et reprise réelle depuis un point de contrôle (les pas repris sont bien postérieurs au dernier pas sauvegardé).

![Sortie réelle de la suite pytest après E3.3-préparation](screenshots/e33-prep-tests.png)

## D. Mesures

### Modèle d'origine sur la validation seule

`eval/reranker/evaluate_reranker.py` charge uniquement la validation (même refus de test que l'entraînement), regroupe les triplets par question (un positif, un ou plusieurs négatifs par question) et calcule le rang du positif parmi tous les candidats classés par score.

| | Questions | Paires | MRR@10 | nDCG@5 | Paires bien classées |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ensemble de la validation | 29 | 74 | 1,000 | 1,000 | 74 / 74 (100 %) |
| Questions préfixées | 14 | 34 | 1,000 | 1,000 | 34 / 34 (100 %) |
| Questions naturelles | 15 | 40 | 1,000 | 1,000 | 40 / 40 (100 %) |

Scores vérifiés individuellement (non un artefact de calcul) : les écarts réels entre score du positif et des négatifs vont de quelques dixièmes à plus de 10 points logit sur les exemples inspectés. **29 questions limitent fortement la portée de ce résultat** : un échantillon de cette taille peut atteindre une séparation parfaite sans garantir la même performance sur l'ensemble des 813 triplets ou sur des données inédites, et aucun intervalle de confiance n'est calculé pour la même raison que dans la section revue IA (cellules trop petites). Ce résultat décrit un modèle générique déjà compétent sur ce lot synthétique particulier, pas un modèle adapté à MaintiDoc.

![Résultats du modèle d'origine sur la validation seule](screenshots/e33-prep-modele-origine.png)

### GPU vérifié libre

`nvidia-smi` avant toute mesure : **0 Mio / 6144 Mio utilisés, 0 % d'utilisation**. Un seul processus listé par `nvidia-smi --query-compute-apps` (mémoire non détaillée par manque de permission) : identifié comme `dwm.exe` (compositeur Windows, contexte GPU minimal et permanent, non lié à ce projet). Le service Ollama tournait en arrière-plan mais sans modèle chargé en VRAM (0 Mio comptabilisés). **Rien n'a été arrêté** : le GPU était déjà disponible, aucune décision à solliciter.

### Mémoire mesurée par essai jetable

Chaque essai : copie temporaire du vrai modèle (pas une copie de poids sur disque, mais une instance de process isolée, jamais sauvegardée), 10 pas maximum sur les données réelles d'apprentissage, `torch.cuda.reset_peak_memory_stats()` avant et `torch.cuda.max_memory_reserved()` après, dossier de sortie supprimé immédiatement, cache GPU vidé. **Aucune perte ni métrique d'entraînement de ces essais n'est publiée ici** — seules la mémoire et la durée, qui sont des mesures d'ingénierie, pas des résultats de qualité de modèle.

| Configuration | Lot / accumulation | Lot effectif | Mémoire GPU réservée (pic) | Part de 6 144 Mio | Durée mesurée (10 pas) |
| --- | --- | ---: | ---: | ---: | ---: |
| A — conservatrice | 2 / 8 | 16 | 3 228 Mio | 52,5 % | 69,9 s |
| B — équilibrée | 4 / 4 | 16 | 3 728 Mio | 60,7 % | 54,8 s |
| C — rapide | 8 / 2 | 16 | 5 064 Mio | 82,4 % | 36,9 s |
| D — grand lot effectif | 4 / 8 | 32 | 4 132 Mio | 67,3 % | 30,1 s |

Les quatre configurations tiennent dans 6 Go. Les durées par pas incluent un effet de démarrage (compilation des noyaux CUDA, allocateur mémoire) particulièrement visible sur les premiers pas de chaque essai ; les durées ci-dessous utilisent la vitesse de fin d'essai, plus représentative du régime stable.

### Configurations proposées (à comparer sur la validation, non exécutées)

| Configuration | Durée estimée pour 3 époques (332 triplets après plafonnement) | Remarque |
| --- | ---: | --- |
| A — conservatrice | ≈ 6,4 min | Marge mémoire la plus large (2 916 Mio restants) |
| B — équilibrée | ≈ 4,9 min | Bon compromis mémoire/vitesse (2 416 Mio restants) |
| C — rapide | ≈ 3,0 min | Marge la plus faible (1 080 Mio restants) ; un vrai run ajoute l'évaluation périodique sur la validation, qui consommera une partie de cette marge |
| D — grand lot effectif | ≈ 1,2 min | Même ordre de grandeur de mémoire que B, deux fois moins de pas par époque |

Ces durées sont des **minimums** : l'essai jetable désactive l'évaluation et la sauvegarde de points de contrôle (`eval_strategy="no"`, `save_strategy="no"`) pour rester strictement « jetable » ; un entraînement réel active les deux et sera donc plus lent que ces chiffres. Le choix final revient à la validation humaine du professeur, pas à cette préparation.

## E. Tests et publication

La suite complète compte **572 réussites** (563 + 9 nouveaux tests sur `train_reranker.py`), zéro test ignoré, zéro échec. Ruff et `git diff --check` ont réussi. Aucun poids de modèle, secret, `exports/`, `CLAUDE.md` ni `AGENTS.md` dans le commit.

## Conditions restantes avant l'entraînement

- Accord écrit du professeur et bascule manuelle de `authorization.start_training` à `true` dans le profil — aucune des deux n'a été faite ici.
- Revue humaine des 769 triplets encore en attente (ou décision sur un protocole alternatif, qui nécessite elle aussi l'accord du professeur).
- Choix d'une configuration parmi A à D (ou une autre) une fois la validation humaine suffisamment avancée.
- Les résultats du modèle d'origine ci-dessus ne remplacent pas une évaluation post-entraînement : ils documentent seulement le point de départ.
