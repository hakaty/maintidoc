# E3.2 — Dataset candidat et revue humaine

**E3.2 — PARTIELLEMENT TERMINÉE.** Les candidats du reranker sont en attente de validation humaine.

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
