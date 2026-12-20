# E2.4 — Intégration Streamlit du workflow de maintenance

## 1. Résumé

La page **Maintenance** raccorde l’interface Streamlit existante aux parcours LangGraph de consultation et de validation. Elle sépare la réponse documentaire et ses références, les observations visuelles, les données MCP et les incertitudes. L’application affiche le résultat confirmé du serveur avant d’annoncer une création.

## 2. État Git initial et final

Au départ, `main` et `origin/main` pointaient sur `24071e69268046c83fb308f749dd3c5f80b9301d`. Le seul fichier non suivi était `AGENTS.md`. `CLAUDE.md` était ignoré. Les sept archives existantes étaient présentes et le service PostgreSQL répondait. La référence de départ comporte 489 tests réussis et un test historique ignoré. Après démonstration, un relevé en lecture seule a confirmé 388 nœuds de texte et 52 d’image en Partie I, 36 documents M10 et six tickets dans le schéma historique. Le schéma E2.4 distinct comptait sept tickets. Les fichiers locaux de consignes restent hors du commit de clôture.

## 3. Pages et composants

`ui/streamlit_app.py` ajoute l’entrée **Maintenance** lorsque le lanceur fournit une identité locale. `ui/app_pages/maintenance.py` charge la page et `ui/components/maintenance.py` rend les consultations et la revue. Les chemins Assistant, Recherche par image et Document sont conservés. Les modes Simple et Agent restent sur la page Assistant. Les anciens préchargements de modèles se font dans les pages qui les utilisent.

## 4. Parcours utilisateur

Le formulaire permet de poser une question, d’ajouter une photo ou de demander l’historique et les tickets d’un équipement. Les photos sont validées, réencodées sans EXIF et transmises au workflow par un fichier temporaire. Les messages de statut distinguent les informations manquantes, l’accès interdit et l’indisponibilité des services. Les contenus de sources, observations et descriptions sont affichés comme texte. Les [commandes de lancement](DEMO.md#scénarios-e24-dans-streamlit) utilisent un schéma pédagogique dédié.

## 5. Validation humaine et reprise

Avant les boutons **Approuver** et **Refuser**, l’interface affiche l’équipement, le titre, la description et le statut du brouillon. Le navigateur garde dans l’URL le seul identifiant du workflow. Le serveur relit l’état durable E2.3 pour vérifier l’identité et l’accès lors de chaque réouverture. Une décision enregistrée dont le résultat est indisponible peut être reprise explicitement. La modification passe par `replace`, qui révoque la revue précédente. Les contraintes E2.3 sur les tentatives, les autorisations et le reçu transactionnel restent applicables. L’interface ne reçoit aucun jeton d’approbation.

## 6. Démonstration réelle

Les captures sont produites avec Chrome sur le vrai serveur Streamlit, en utilisant les tables du guide synthétique MDX-100 et un schéma PostgreSQL de maintenance distinct. Les comptes et équipements sont fictifs. Chaque résultat effectivement obtenu est référencé dans le README.

| Scénario | Résultat observé dans Chrome |
| --- | --- |
| Question sur le signal fictif VIB-27 | Réponse avec référence à la page 9 du guide synthétique, 19,7 s et zéro appel MCP. |
| Photo du panneau fictif | Le premier essai à froid a atteint le délai du modèle local. Après préchargement du même modèle Ollama, la page a affiché VIB-27, PUMP-001, une référence page 9 et l’historique. Les délais du workflow sont inchangés. |
| Historique et tickets de PUMP-001 | Deux interventions et un ticket ouvert, deux appels MCP en 2,6 s. |
| Brouillon et actualisation | Même identifiant, équipement, titre et description affichés après actualisation. |
| Refus | La base pédagogique comptait six tickets avant et après. |
| Approbation, double clic et deuxième onglet | La base est passée de six à sept tickets. Après la nouvelle action depuis le second onglet et son actualisation, elle comptait toujours sept tickets et la page affichait le même identifiant confirmé. |

## 7. Tests et Ruff

Les huit tests E2.4 distinguent cinq vérifications AppTest avec substitutions et trois intégrations AppTest utilisant PostgreSQL et MCP réels. Ces dernières couvrent le refus, l’approbation, la réouverture, le remplacement du brouillon et la reprise après perte de la première réponse. Dans le test de perte de réponse, le faux transport perd uniquement le retour après l’écriture réelle. La référence avant E2.4 est de 489 réussites. L’exécution intégrale a donné **497 réussites, zéro échec et un test ignoré en 615,83 s**. La relance ciblée finale a donné **8 réussites en 49,28 s**. Ruff et `git diff --check` passent.

## 8. Export historique

Le test historique est ignoré parce que `pg_dump` est absent du PATH Windows. La suite signale aussi l’avertissement historique de dépréciation de PyMuPDF. Les tests existants sont conservés.

## 9. Captures et README

Les huit captures E2.2 et les cinq captures E2.3 restent affichées directement. La section E2.4 présente les nouvelles preuves Streamlit dans le même format.

- [Réponse documentaire avec référence](screenshots/e24-document.png)
- [Analyse de la photo pédagogique](screenshots/e24-visuel.png)
- [Historique et tickets MCP](screenshots/e24-mcp.png)
- [Brouillon après actualisation](screenshots/e24-brouillon.png)
- [Refus](screenshots/e24-refus.png)
- [Création confirmée](screenshots/e24-creation.png)
- [Résultats de la suite complète](screenshots/e24-tests.png)

## 10. Commit

Le commit contenant ce rapport rassemble le raccordement Streamlit, les tests, les captures et la documentation. Le SHA est communiqué dans le compte rendu de publication.

## 11. Push et lien GitHub

La publication est limitée à `origin/main` sur le [dépôt MaintiDoc](https://github.com/hakaty/maintidoc). La vérification de clôture compare le SHA distant ainsi que le README et les captures téléchargés depuis GitHub.

## 12. Limites

Ce prototype est démontré sur l’adresse de bouclage. L’identité est fixée par le lanceur de confiance et ne constitue pas une authentification de production. L’accès documentaire est un accord local du lanceur pour le document configuré. Les observations restent des données et n’établissent aucun diagnostic. La réussite systématique de l’analyse photo à froid est **NON VÉRIFIÉE**. Une interruption réseau réelle après écriture est **NON VÉRIFIÉE** dans Chrome. Elle a été simulée dans AppTest avec une écriture MCP et PostgreSQL réelle. Les modes historiques conservent leur comportement de consultation.

## 13. Checklist E2.4

- [x] Navigation Maintenance et modes historiques préservés.
- [x] Consultation, photo, sources, historique et tickets sur des sorties structurées.
- [x] Revue exacte, refus, approbation et remplacement dans Streamlit.
- [x] Rerun et reprise sans doublon couverts par les tests ciblés.
- [x] Huit tests ciblés réussis.
- [x] Suite intégrale sans échec, Ruff et contrôle du diff réussis.
- [x] Démonstration Chrome avec photo, consultation et décision humaine.

## 14. Recommandation pour E2.5

Rejouer les scénarios E2.1 à E2.4 dans un environnement isolé et confirmer les parcours de dégradation et de reprise avant la validation d’ensemble.
