# E3.1 — Préparation et référence du classement documentaire

## Départ et périmètre

Le point de départ est le commit M10 `e4cd43010a253934b9139438e38a265f72b50a73`, synchronisé avec la branche distante. Les seuls fichiers de consignes locaux sont restés en dehors du commit. Les sept archives antérieures ont passé le contrôle CRC. Le cahier des charges, notamment les sections 5 et 10, demande une comparaison en trois temps et 800 à 1 500 triplets vérifiés pour l’adaptation. E3.1 couvre la référence sans reranker.

L’archive synthétique M10 a été restaurée dans une nouvelle base PostgreSQL avec le schéma `maintidoc_corpus_evale31`. Elle comprend 36 éditions de 34 documents et six équipements. Les requêtes portent sur les 40 passages de type texte, natifs ou OCR, parmi les 152 nœuds textuels de l’index M10. Le classement hybride utilise la fonction M10 avec un filtre de type texte et jusqu’à dix résultats sur l’ensemble du corpus. Les tables, leurs lignes, les légendes et les images sont hors de cette mesure. L’identifiant de l’équipement, la version attendue et la famille annotée ne sont pas transmis au moteur comme filtres.

## Jeu pilote et séparation

Les 24 questions couvrent les repères, les valeurs proches, les versions, des légendes ambiguës et des termes visibles uniquement dans un scan. Les jugements ont été rédigés par l’assistant à partir des sorties d’extraction et du contenu synthétique. Les exemples attribuent 2 à une preuve directe, 1 à un passage utile mais partiel ou corroborant. Un passage sans jugement reçoit 0 pour le calcul. Le script a confronté les 40 jugements à l’index restauré et aux PDF d’origine. Ils portent sur 31 passages distincts, dont quatre vérifiés à nouveau par OCR local. La revue humaine reste en attente pour toutes les questions. [Jeu versionné](../eval/corpus_ranking_gold_v1.yaml)

| Ensemble | Équipements | Éditions | Questions |
| --- | --- | ---: | ---: |
| Réserve d’apprentissage | Silex 70 | 5 | 4 |
| Validation | Brume 90 | 5 | 4 |
| Test | Azur 40, Azur 42, Nectar 41, Nectar 43 | 26 | 16 |

Chaque équipement et toutes ses éditions appartiennent à un seul ensemble. Azur 40, Azur 42, Nectar 41 et Nectar 43 restent ensemble, car certains repères se répondent entre documents et familles, en particulier Q-14, N-05 et V-23. Le contrôle rejette les identifiants de document, empreintes PDF, passages indexés et extraits identiques traversant deux ensembles, ainsi que les questions identiques ou les références hors ensemble. Il ne détermine pas si des reformulations différentes portent le même sens. Le corpus global constitue l’univers de recherche de la référence. Les candidats retournés d’autres ensembles ne deviennent pas des exemples d’entraînement. La réserve actuelle est trop petite pour l’adaptation et la validation ne couvre qu’un équipement.

## Méthode et reproduction

- **Recall@5**. Nombre de passages pertinents distincts parmi les cinq premiers, divisé par le nombre total de passages jugés pertinents pour la question. Hit@5 serait seulement une indication de présence.
- **nDCG@5**. Gains de `2^grade − 1` pondérés par `1/log₂(rang + 1)`, puis divisés par le score du classement idéal des jugements.
- **MRR@10**. Moyenne de l’inverse du rang du premier passage pertinent parmi les dix premiers. Une question sans passage pertinent retrouvé contribue zéro.

Les moyennes donnent le même poids à chaque question. Un doublon de résultat conserve son rang et ne reçoit aucun gain supplémentaire. L’identifiant d’une preuve combine document, version, page et élément. Le jeu compte 14 questions avec un passage pertinent, cinq avec deux, quatre avec trois et une avec quatre.

Les résultats conservent les rangs par question, le profil de l’index, les empreintes du jeu, du manifeste, du script et du prompt de reformulation, ainsi que les paramètres et versions utilisés. Les empreintes des fichiers texte sont calculées avec des fins de ligne LF, quel que soit le système. L’archive M10 restaurée a pour SHA-256 `4e3f14712c87b90dd1e69e18e74adc09bb19883a02e7ae58a1af40c4427ff4ba`. L’empreinte des passages et vecteurs évalués est `6ae52e9f86899970e43ee1a49d4d78515f7f46a2d9c7dc724adea88232389a68`. [Résultats détaillés](../eval/corpus_ranking_baseline_v1.json)

La référence utilise PostgreSQL 16.15, pgvector 0.8.7 et BGE-M3 sur CPU, à la révision `5617a9f61b028005a4858fdac845db406aefb181`. La recherche associe cosinus et plein texte français. L’index M10 configure HNSW avec `m=16`, `ef_construction=64` et `ef_search=40`. Le seuil sémantique vaut 0,50, le budget de contexte 2 500 jetons et le paramètre RRF 60. Le passage avec reformulations utilise Qwen2.5 local et le prompt versionné `query_rewrite_v1.md`.

Recréer une base d’évaluation, y diriger `DATABASE_URL`, puis restaurer une archive M10 correspondant au manifeste versionné. Configurer `CORPUS_TESSDATA` pour le français et l’anglais. Avec les poids locaux existants, l’option `--include-expansion` ajoute une mesure réelle utilisant les reformulations Ollama. Le premier passage conserve le classement M10 sans reformulation et constitue le point de comparaison reproductible.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -m app.corpus --schema maintidoc_corpus_evale31 --root exports/e31/index restore exports/corpus-m10.zip
python -m eval.run_corpus_ranking --schema maintidoc_corpus_evale31 --root exports/e31/index --include-expansion --output exports/e31/metrics.json
```

## Résultats réels

| Configuration | Ensemble | Questions | Recall@5 | nDCG@5 | MRR@10 |
| --- | --- | ---: | ---: | ---: | ---: |
| Sans reformulation | Tous | 24 | 0,9375 | 0,9485 | 1,0000 |
| Sans reformulation | Test | 16 | 0,9062 | 0,9227 | 1,0000 |
| Avec reformulations Ollama | Tous | 24 | 0,9514 | 0,9418 | 0,9792 |
| Avec reformulations Ollama | Test | 16 | 0,9271 | 0,9407 | 1,0000 |

Les deux exécutions ont donné les mêmes scores par question. Sans reformulation, les 24 classements sont identiques entre les exécutions. Avec reformulations, deux classements diffèrent sans changer les scores par question. Lors de la mesure publiée, douze requêtes à Ollama ont reçu une réponse HTTP 200. Les médianes observées sont de 149 ms sans reformulation et 350 ms avec reformulations. Elles portent sur la recherche de ce pilote et dépendent du chargement des modèles.

Dans le test, le premier résultat est pertinent pour les 16 questions dans les deux configurations. Le rappel est plus bas parce que certaines questions demandent plusieurs preuves. Ainsi, sans reformulation, `e31-010` retrouve deux de ses trois passages dans les cinq premiers. Elle aurait un Hit@5 de 1 et a un Recall@5 de 2/3. Le MRR élevé laisse peu de marge sur ce jeu. Les chiffres ne suffisent pas à conclure sur le bénéfice général des reformulations. [Capture des résultats mesurés](screenshots/e31-classement-reference.png)

## Candidat reranker

Le candidat retenu est `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, révision `1427fd652930e4ba29e8149678df786c240d8825`, licence Apache 2.0. Le modèle publié a été entraîné sur mMARCO, qui inclut des données en français. Le fichier Safetensors FP32 annoncé pèse 471 Mo, contre 2,27 Go pour BGE reranker v2 m3. [Fiche du modèle](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1) · [Révision](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/commit/1427fd652930e4ba29e8149678df786c240d8825) · [Données mMARCO](https://huggingface.co/datasets/unicamp-dl/mmarco) · [Poids BGE reranker](https://huggingface.co/BAAI/bge-reranker-v2-m3/tree/main)

Le dépôt dispose déjà de Python 3.11.9, Sentence Transformers 6.2.0, Transformers 5.22.1 et PyTorch 2.14.1+cu126. L’import local de `CrossEncoder` et son option de révision ont été vérifiés. Aucun poids de reranker n’a été trouvé dans les caches locaux examinés. La mémoire d’inférence, la latence et la qualité du candidat sur la RTX 3060 Laptop de 6 Go sont **NON VÉRIFIÉES**. Le poids sur disque ne chiffre ni les activations ni la mémoire utilisée simultanément par Ollama. [API CrossEncoder](https://www.sbert.net/docs/cross_encoder/usage/usage.html)

Le modèle scorerait des paires question–passage après la récupération et les filtres. Les vecteurs BGE-M3 et les identifiants de citation resteraient identiques. Aucun coût de réindexation n’est attendu pour ce reclassement seul. L’évaluation suivante devra geler les dix candidats par question, comparer la référence, le reranker d’origine et le modèle adapté, puis mesurer la mémoire et la latence par petit lot, en séquence avec Ollama. Le rappel des candidats à dix fixe le plafond de ce reclassement. Les poids n’ont pas été téléchargés ni entraînés pendant E3.1.

## Limites et suite

Le pilote mesure la récupération de preuves textuelles en français. Il ne mesure ni la génération de réponses, ni les décisions de clarification, ni la recherche visuelle, ni la généralisation à de nouvelles familles. Les jugements sont vérifiés contre les sources sans revue humaine indépendante. Une référence absente des jugements peut néanmoins être utile. Aucun résultat du pilote ne permet d’annoncer que la cible de 800 à 1 500 triplets vérifiés est atteinte.

Avant l’adaptation, diversifier la réserve d’apprentissage avec des équipements et révisions disjoints du test, faire relire les passages utiles et des négatifs difficiles qui ne sont pas des preuves valides, puis figer des triplets avec leur provenance et les décisions de revue. Garder l’ensemble test hors du choix de modèle, des seuils et des hyperparamètres. L’authentification multi-utilisateur et le conteneur GPU Docker demeurent **NON VÉRIFIÉS** dans E3.1.

## Tests et clôture

- [x] Les **41 tests ciblés** ont réussi, sans échec ni test ignoré. Les cas déterministes testent les métriques, les doublons, la coupure au rang 10, les empreintes, les fuites et les références PDF. Les tests du corpus incluent PostgreSQL et Tesseract locaux. L’avertissement historique concerne l’import `fitz`.
- [x] Les deux mesures exploitent les vrais résultats BGE-M3 et PostgreSQL. Le mode avec reformulations utilise Ollama local.
- [x] Ruff et `git diff --check` ont réussi.
- [x] La capture E3.1 est intégrée au README avec les 27 captures existantes.
- [ ] Relecture humaine indépendante, constitution de 800 à 1 500 triplets et mesure du reranker d’origine.

La suite complète des 500 tests a réussi au commit initial M10. Elle n’a pas été rejouée en E3.1, dont les changements sont limités à l’évaluation, aux tests associés et à la documentation.
