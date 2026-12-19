# FINAL REPORT E2.1 — Serveur MCP de maintenance

## 1. Résumé exécutif

Le serveur de maintenance est opérationnel en local sur le transport MCP stdio. Il donne accès à l’inventaire autorisé, à l’historique et aux tickets non clos dans un schéma PostgreSQL dédié. L’outil de création contrôle les autorisations et refuse toute écriture tant que l’approbation n’est pas vérifiable.

## 2. État Git initial et final

La branche main pointe sur fb33893 et compte deux commits d’avance sur origin/main. L’inspection initiale a recensé 12 fichiers suivis modifiés et 18 fichiers non suivis, dont AGENTS.md. Les fichiers étaient hors de l’index Git. Le développement E2.1 reste dans la copie de travail. Aucun commit, branche, tag ni push n’a été créé.

## 3. Protection des modifications M10

La reprise a comparé git status et git diff. Les modifications du pipeline d’ingestion et du RAG, le module app/corpus, les deux sources du corpus, les tests, le benchmark, les prompts et la documentation M10 sont préservés. Les changements E2.1 dans les fichiers partagés portent sur la feuille de route, la matrice et les dépendances facultatives. AGENTS.md et CLAUDE.md restent alignés.

Les cinq archives historiques, legacy-check.zip et m10-36-documents.zip ont passé leur contrôle d’intégrité ZIP. En lecture seule, les tables historiques comptent encore 388 lignes texte et 52 lignes image. Le registre M10 compte 36 versions documentaires.

Pour séparer durablement les travaux, après autorisation, préparer deux branches locales à partir de fb33893. Capturer sur la première l’état M10, avec sélection des blocs dans les fichiers partagés, puis commiter séparément E2.1 sur la deuxième. Conserver les archives de données et les consignes locales hors de cette opération. Cette stratégie est proposée et n’a pas été exécutée.

## 4. Architecture du serveur MCP

Le client lance un sous-processus Python indépendant. Le SDK traite le transport stdio et la découverte. Pydantic valide les entrées et les réponses. Le dépôt de données contrôle les droits et lit PostgreSQL dans une transaction en lecture seule. L’inventaire est une ressource MCP. Les trois outils restent indépendants du RAG.

## 5. Dépendances et versions

Python 3.11, SDK MCP officiel 1.30.0, Pydantic 2.14.1, HTTPX 0.28.1 et psycopg 3.3.6. Les dépendances MCP supplémentaires sont figées dans le groupe maintenance. La résolution préalable n’a demandé aucune mise à niveau des dépendances installées. pip check a réussi. [SDK officiel 1.30.0](https://pypi.org/project/mcp/1.30.0/)

## 6. Fichiers créés

- app/mcp/__init__.py, app/mcp/config.py, app/mcp/server.py et app/mcp/repository.py
- app/mcp/schema_v001.sql, app/mcp/demo_data.sql et app/mcp/seed.py
- tests/test_maintenance_mcp.py, docs/MCP.md et ce rapport

## 7. Fichiers modifiés

.env.example, .gitignore, pyproject.toml, README.md et docs/00_conformite.md. Les deux fichiers SQL E2.1 sont explicitement inclus dans le paquet Python. Leur présence a été vérifiée dans le wheel construit.

## 8. Schéma de la base de maintenance

La migration 001 crée quatre entités principales, equipment, interventions, tickets et maintenance_users. Les groupes, l’appartenance et les droits par équipement sont enregistrés dans access_groups, memberships et equipment_grants. schema_versions enregistre les migrations appliquées. Les clés étrangères protègent les relations. Un verrou transactionnel protège l’initialisation concurrente.

## 9. Statistiques des données fictives

| Données | Nombre réel |
| --- | ---: |
| Équipements | 6, dont 3 de chaque famille |
| Interventions historiques | 12 |
| Tickets | 6 |
| Utilisateurs fictifs | 3 |
| Groupes | 2 |

L’initialisation exécutée deux fois maintient ces nombres. Les tickets comprennent trois ouverts, un en cours et deux clos.

## 10. Outils MCP disponibles

- get_equipment_history(equipment_id)
- get_open_tickets(equipment_id)
- create_ticket(equipment_id, title, description, approval_token)

La ressource maintenance://equipment expose l’inventaire autorisé. Les tickets « non clos » comprennent les états ouvert et en cours.

## 11. Exemples d’appels réels

| Appel pour demo_pompes | Résultat observé |
| --- | --- |
| Historique PUMP-001 | INT-PUMP-001-2 et INT-PUMP-001-1 |
| Tickets PUMP-001 | T-001. Le ticket clos T-002 est filtré. |
| Historique COMP-001 | access_denied |
| Création PUMP-001 avec jeton arbitraire | approval_required |

## 12. Résultats des tests MCP

Les sept tests E2.1 ont réussi. Le client officiel et le serveur ont négocié le protocole 2025-11-25 et fermé leurs sessions. Les appels ont été vérifiés sur PostgreSQL, sans doublure du serveur ou de la base.

## 13. Résultats PostgreSQL

Version vérifiée 16.15. La migration et l’initialisation ont réussi en schéma autonome. L’intégration vérifie l’idempotence, le rejet d’une clé étrangère invalide et la traduction d’une panne de connexion en erreur structurée.

## 14. Résultats des tests de sécurité

Les utilisateurs absents ou inconnus et les demandes entre groupes ont été refusés. Les paramètres hors schéma, y compris les tentatives de changement d’identité dans les arguments, ont été rejetés. Les refus de création laissent le nombre de tickets inchangé. La description contenant une injection factice est restituée comme donnée de l’historique, sans traitement par un modèle.

## 15. Résultats pytest avant et après

Référence acceptée avant E2.1, 446 réussis, zéro échec et un test historique ignoré. Le test natif d’export/restauration Partie I est **NON VÉRIFIÉ** dans cette suite Windows, car pg_dump est absent du PATH.

Après E2.1, 453 tests ont réussi, zéro a échoué et le même test historique a été ignoré. La suite complète a duré 296,29 secondes. Les tests Partie I, M10 et les sept tests E2.1 ont été exécutés.

## 16. Résultats ruff

ruff check --no-cache . et git diff --check réussissent.

## 17. Commandes de reproduction

```powershell
python -m pip install -e '.[maintenance]'
docker compose up -d --wait db
python -m app.mcp.seed
$env:MAINTIDOC_MCP_USER_ID = 'demo_pompes'
python -m app.mcp.server
```

L’hôte MCP lance le serveur en sous-processus. Les tests vérifient sa découverte avec `python -m pytest -q tests/test_maintenance_mcp.py`. La suite complète se lance avec `python -m pytest -q -ra`, avec les ressources OCR du M10 déjà configurées.

## 18. Matrice de conformité mise à jour

La [matrice](00_conformite.md) relie les résultats E2.1 aux exigences de connexion MCP, de structuration, de séparation des droits et de création après approbation. La [feuille de route](../README.md#feuille-de-route-officielle) retient les quatre étapes du professeur et le statut suspendu du M10.

## 19. Checklist d’acceptation

- [x] Serveur MCP réel et découverte des trois outils.
- [x] Historique, inventaire et tickets non clos consultables avec une identité autorisée.
- [x] Accès entre groupes refusé et aucune création sans approbation possible.
- [x] PostgreSQL, données fictives, idempotence et intégrité référentielle vérifiés.
- [x] Partie I, données et modifications M10 préservées.
- [x] Nouveaux tests, ruff et documentation vérifiés.
- [x] Suite de non-régression complète, avec le même test historique ignoré.

## 20. Limitations et travail restant pour E2.2

L’identité est fixée par le lanceur de confiance local. Les tests établissent la séparation entre les identités fictives dans ce périmètre. Une intégration distante et une authentification multi-utilisateur sont **NON VÉRIFIÉES**, hors E2.1. E2.2 raccordera le client MCP à l’orchestration et devra établir l’identité dans un contexte fiable. E2.3 apportera l’approbation humaine vérifiable. Le corpus M10 demeure suspendu.

E2.1 — SERVEUR MCP TERMINÉ ET VÉRIFIÉ.
Partie I et modifications M10 préservées.
En attente de validation avant E2.2.
