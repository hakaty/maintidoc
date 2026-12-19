# Rapport final M10 — Corpus multidocument, OCR et métadonnées

## 1. Résumé exécutif

La chaîne M10 a généré, indexé et restauré les 36 PDF synthétiques. L’index contient 152 nœuds textuels et 40 nœuds visuels. Les quatre pages matricielles ont été traitées par Tesseract. La recherche réelle et Ollama ont relié les réponses à leurs documents, éditions et éléments. La Partie I reste dans son index et ses répertoires historiques.

## 2. État Git initial et final

Le dépôt a démarré propre sur main, à fb33893. Les 189 fichiers suivis et les deux commits locaux d’avance sur origin/main étaient présents. Le HEAD final reste fb33893. Les changements M10 sont dans la copie de travail. Aucune branche, aucun tag, aucun commit et aucun push n’ont été créés.

## 3. Mise à jour d’AGENTS.md et CLAUDE.md

Les deux fichiers locaux ont le même contenu. Ils reprennent la feuille de route complète, le périmètre du jalon demandé, la stack, la conservation des données et des tests, la confidentialité et les règles Git. CLAUDE.md reste ignoré et les consignes n’ont pas été publiées.

## 4. Décisions techniques

Le corpus utilise un schéma PostgreSQL dédié avec pgvector. Le stockage local conserve le PDF d’origine et ses images sous des chemins isolés par édition et publication. La génération utilise les modèles déjà installés. Les légendes en français sont recherchées avec BGE-M3 et la recherche directe par image conserve MobileCLIP. Les deux encodeurs sont chargés successivement pendant l’ingestion.

## 5. Architecture multidocument finale

PDF ou manifeste → lecteur LlamaIndex/PyMuPDF → OCR local sur les pages concernées → embeddings MobileCLIP puis BGE-M3 → publication atomique du registre et des deux index → récupération PostgreSQL avec filtres → réponse locale et vérification des citations.

La transaction couvre les deux tables de vecteurs et le registre. Les fichiers sont préparés avant la transaction. Une version échouée ou une mise à jour concurrente ne rend pas visibles de nœuds partiels. Les fichiers préparés qui ne sont référencés par aucune publication restent isolés sous la racine de travail.

## 6. Fichiers créés

- Consignes et documentation. AGENTS.md, docs/CORPUS.md et ce rapport.
- Corpus. data/corpus/content.json, data/corpus/manifest.json et scripts/generate_corpus.py.
- Application. app/corpus/\_\_init\_\_.py, app/corpus/\_\_main\_\_.py, app/corpus/manifest.py, app/corpus/index.py, app/corpus/ingest.py, app/corpus/search.py, app/corpus/backup.py et app/ingestion/ocr.py.
- Prompt, tests et benchmark. prompts/corpus_answer_v1.md, tests/test_corpus.py, eval/corpus_visual_v1.json et eval/run_corpus_visual.py.

Les 36 PDF, les archives et les traces d’exécution sous data/corpus sont des artefacts locaux régénérables.

## 7. Fichiers modifiés

- Configuration et exclusions Git/Docker. .gitignore, .dockerignore et pyproject.toml.
- Pipeline existant. app/ingestion/llamaindex_reader.py, app/ingestion/pipeline.py, app/rag/retriever.py, app/rag/service.py et scripts/export_index.py.
- Documentation. CLAUDE.md, README.md, data/README.md, docs/00_conformite.md et docs/DEMO.md.

## 8. Organisation du corpus

Les pompes Azur 40, Azur 42 et Brume 90 forment la première famille. Les compresseurs Nectar 41, Nectar 43 et Silex 70 forment la seconde. Chaque famille contient trois documents dans chacune des six catégories. Deux manuels ont une révision v2. Toutes les données, illustrations et interventions sont fictives et produites pour ce projet pédagogique. Le manuel Lowara reste hors du corpus M10.

## 9. Statistiques réelles

| Indicateur | Observation |
| --- | ---: |
| PDF générés et indexés | 36 sur 36 |
| Pompes / compresseurs | 18 / 18 |
| Identifiants documentaires / éditions | 34 / 36 |
| Pages / pages OCR | 40 / 4 |
| Passages / tableaux / images | 40 / 36 / 40 |
| Nœuds textuels / visuels | 152 / 40 |
| Doublons en base | 0 |
| Versions inchangées à la réingestion | 36 |
| Durée initiale / réindexation ciblée | 104,218 s / 81,906 s |
| Durée de la réingestion inchangée | 0,125 s |
| Pic CUDA alloué BGE-M3 / MobileCLIP | 1 107,2 Mio / 460,3 Mio |

Deux générations ont donné le même manifeste et les mêmes empreintes, avec un SHA-256 de manifeste égal à 515fc1e6f37f20517360dbcc65ac48025cff6d019598f23f1533a2ff5c7e9b13.

## 10. Métadonnées et versions

Chaque édition porte un identifiant, une version, un titre, une famille, un type, une source, un SHA-256, des groupes, une provenance et son statut synthétique. L’équipement précis est renseigné dans les 36 PDF. Les nœuds héritent du document et de sa version. Les identifiants d’éléments sont stables pour le même fichier et la même édition. Les six documents partagés portent les deux groupes fictifs.

## 11. OCR réel

Tesseract a traité les pages 2 de Brume 90 (guide de dépannage), Azur 40 (journal Alizé), Nectar 43 (guide des légendes) et Silex 70 (rapport d’image) avec fra+eng à 165 ppp. Dans les PDF, ces pages contiennent chacune une image et aucune couche native de texte. ARCHIPELBRUME et NECTARLUCIDE ont été retrouvés dans PostgreSQL à la page 2 avec provenance OCR. Un test d’initialisation invalide vérifie le refus de publication en cas d’échec OCR.

Lors d’une invocation réelle sur NECTARLUCIDE, l’injection a été signalée. Le passage concerné a été écarté du contexte de génération et l’assistant a refusé de produire une réponse sans citation valide.

## 12. Recherche textuelle réelle

| Requête | Premier résultat ou vérification | Mesure |
| --- | --- | ---: |
| Repère Q-14, Azur 40 et Azur 42 | Manuel Azur 40 v1, page 1, requête de famille réelle | 2 746,8 ms à froid |
| ARCHIPELBRUME | Guide Brume 90 v1, page 2, texte OCR | 90,5 ms |
| NECTARLUCIDE | Guide Nectar 43 v1, page 2, texte OCR | 81,6 ms |
| Repère Q-17, écran révisé | Manuel Azur 40, version v2 filtrée, page 1 | 95,5 ms |
| V-23, vibration et pression | Guide Nectar 41 v1, page 1. Tous les résultats portent compressor_team. | 87,3 ms |

Les relevés portent sur les appels isolés de cette exécution. Les filtres de famille, d’identifiant, de version et de groupe ont également été exercés par les tests d’intégration.

## 13. Recherche visuelle réelle

La recherche à partir du PNG du circuit bleu a classé la figure de pumps_diagram_azur40 v1 page 1 en première position, à 0,99999 de similarité brute. Le second résultat était un autre document sur Azur 40, puis trois documents de la famille des compresseurs. La requête à froid, chargement de MobileCLIP compris, a pris 2 120,2 ms. Après restauration, la figure a conservé son identifiant et son média pointait vers la racine de l’index restauré.

Sur la même figure, Qwen2.5-VL via Ollama a décrit le collecteur et la roue et a confirmé une citation de type image. La référence validée est pumps_diagram_azur40, v1, page 1, élément e09fb61c7b2d55999a8e171bcd20c2b7b.

## 14. Citations multidocuments

Ollama a relié Q-14 au manuel Azur 40 v1 et Q-17 à la v2. Les citations renvoient toutes deux à la page 1 avec des identifiants distincts. Un troisième document de l’autre famille a été vérifié sur des résultats réels par le résolveur.

| Document | Version | Page | Élément |
| --- | --- | ---: | --- |
| pumps_manual_azur40 | v1 | 1 | e7536662316da5b629070556abfffc9f2 |
| pumps_manual_azur40 | v2 | 1 | eb43cd36b8f59523eafebba61d48d90a7 |
| compressors_manual_nectar41 | v1 | 1 | e53c2109ca85d565d9bc3e059ca049f6b |

Un jeton hors des sources récupérées a été rejeté. La validation vérifie l’identité de l’élément et la page. Le contrôle sémantique automatique du soutien de chaque affirmation relève de l’évaluation ultérieure.

## 15. Benchmark visuel français

Essai reproductible sur 8 requêtes annotées, 36 PDF et CPU.

| Stratégie | Résultats attendus dans le top 5 | MRR@5 | Latence médiane |
| --- | ---: | ---: | ---: |
| MobileCLIP, français direct | 7/8 | 0,6813 | 53,5 ms |
| MobileCLIP, reformulations anglaises manuelles | 6/8 | 0,6875 | 44,7 ms |
| BGE-M3, légendes françaises | 8/8 | 0,9375 | 125,1 ms |

La mémoire résidente du processus a été mesurée à environ 1 334 Mio après MobileCLIP et 2 690 Mio après BGE-M3. Ces mesures incluent le processus Python et ses bibliothèques. La vitesse de première requête n’est pas représentée par la médiane. Aucun nouvel encodeur n’a été nécessaire sur ce jeu.

## 16. Résultats pytest avant et après

Avant modification du pipeline, 425 tests ont réussi, zéro a échoué et un test a été ignoré. Le test historique d’export/restauration ne trouve pas pg_dump dans le PATH Windows.

Après modification, 446 tests ont réussi, zéro a échoué et le même test a été ignoré. La suite finale a duré 297,32 secondes. Les 21 tests M10 couvrent les métadonnées, les deux entrées d’ingestion, la protection des chemins, le vrai OCR, les citations, les transactions et la restauration sur PostgreSQL. Les tests PostgreSQL M10 utilisent des embeddings simulés. Les mesures d’indexation et de recherche ci-dessus proviennent des modèles réels.

## 17. Résultats ruff

ruff check --no-cache . a réussi avant et après les modifications.

## 18. Intégration PostgreSQL et Docker

PostgreSQL 16.15 avec pgvector 0.8.7 a servi à l’indexation et à la restauration réelles. Compose a validé les profils CPU et GPU. L’image CPU finale a été construite, la commande M10 s’y est lancée et l’export Partie I a réussi avec son client PostgreSQL. Les builds et l’exécution de l’image GPU Docker sont **NON VÉRIFIÉS**. L’indexation sur le GPU RTX 3060 Laptop a été mesurée en environnement natif.

Deux essais de l’interface CLI avec les vrais modèles ont utilisé un troisième schéma dédié. L’entrée PDF unique a publié une version. L’entrée dossier a reconnu cette version et publié la deuxième.

## 19. Export et restauration

L’archive M10 de 1 826 447 octets a restauré les 36 versions, les 152 nœuds textuels, les 40 nœuds visuels et leurs fichiers dans le schéma maintidoc_corpus_restore. L’export historique exécuté en conteneur inclut les tables de la Partie I et exclut les schémas M10. Le manuel Lowara conserve son SHA-256 et ses tables sont restées à 388 lignes texte et 52 lignes image. Les cinq archives historiques ont passé leur contrôle d’intégrité.

## 20. Commandes de reproduction

```powershell
docker compose up -d --wait db
python -m scripts.generate_corpus
python -m app.corpus ingest --manifest data/corpus/manifest.json
python -m app.corpus search --query "ARCHIPELBRUME" --document-id pumps_troubleshooting_brume90
python -m app.corpus answer "Compare les repères du manuel Azur 40 v1 et v2." --document-id pumps_manual_azur40
python -m eval.run_corpus_visual
python -m app.corpus export exports/corpus-m10.zip
python -m app.corpus --schema maintidoc_corpus_restore restore exports/corpus-m10.zip
python -m pytest -q -ra
python -m ruff check --no-cache .
```

Les répertoires OCR, le profil CPU et le retour arrière sont décrits dans le [guide du corpus](CORPUS.md).

## 21. Matrice de conformité

Le [complément de la matrice](00_conformite.md) référence le corpus autorisé, l’extraction et l’OCR, les références par édition, les filtres de récupération et les preuves de l’index réel. L’authentification, les autorisations de bout en bout, MCP, les approbations et l’adaptation du reranker restent attribués aux jalons de la feuille de route.

## 22. Problèmes rencontrés et corrections

Tesseract n’était pas installé dans le PATH Windows. Les données françaises et anglaises ont été récupérées de l’image locale. Le pilote PostgreSQL synchrone a été aligné sur celui de la Partie I pour les réglages HNSW liés en requête. Le filtrage par document a été corrigé en tenant compte de la clé document_id réservée par LlamaIndex. Les 36 versions ont ensuite été réindexées, avec une seule version publiée par couple document/édition.

Le VLM omettait les jetons de citation en réponse libre. Un format JSON contraint transmet les références choisies au résolveur, qui conserve la même vérification du document, de la version, de la page et de la figure.

## 23. Limitations restantes

L’accès M10 est une fonction locale. La validation d’identité, l’autorisation à l’affichage et les tests d’isolation de bout en bout sont **NON VÉRIFIÉS** et relèvent du M11. Le benchmark visuel s’appuie sur huit exemples synthétiques. Une généralisation à d’autres équipements, la latence p95 et l’efficacité générale de la défense contre l’injection sont **NON VÉRIFIÉES**. Les chemins d’images renvoyés sont locaux.

## 24. Checklist d’acceptation M10

- [x] AGENTS.md et CLAUDE.md cohérents et locaux.
- [x] Partie I, Lowara, tests historiques et commits préservés.
- [x] 36 PDF générés, 18 par famille, et 36 versions réellement publiées.
- [x] Métadonnées, versions, OCR réel et images originales conservés.
- [x] Recherches texte et image, filtres et citations vérifiés.
- [x] Réingestion sans doublon et remplacement ciblé avec protection des autres documents.
- [x] Export et restauration réels dans un schéma isolé.
- [x] 446 tests réussis et le même test historique ignoré.
- [x] ruff et documentation M10 à jour.

## 25. Recommandation pour M11

Après validation du M10, ouvrir une branche dédiée avec autorisation, puis réutiliser le registre et les filtres existants pour faire appliquer les droits dérivés de l’identité avant la récupération et à l’ouverture de chaque source.

M10 — CORPUS MULTIDOCUMENT TERMINÉ ET VÉRIFIÉ.
Partie I préservée.
En attente de validation avant M11.
