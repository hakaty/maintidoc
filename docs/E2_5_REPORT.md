# E2.5 — Validation et démonstration de l’étape 2

## 1. Résumé exécutif

La démonstration relie Streamlit, LangGraph, Ollama, MCP stdio et PostgreSQL sur un guide et des équipements fictifs. Elle couvre la consultation, la revue du brouillon, le refus, la création confirmée, la reprise et les erreurs. Le parcours combiné est observé avec ses références et ses appels réels.

## 2. État Git initial et final

Le dépôt a commencé sur `main` et `origin/main` au SHA `6f918905874df4f3c085c1d83a8cf1d5fecf6d60`. Seul `AGENTS.md` était non suivi et `CLAUDE.md` était ignoré. Le README de référence contient vingt captures directement affichées. Les sept archives historiques passent leur contrôle CRC. Le serveur de démonstration utilise le schéma `maintidoc_maintenance_e25demo` et les tables isolées du guide synthétique MDX-100. M10 reste suspendu.

## 3. Matrice des scénarios

| Cas | État | Conditions et preuve observée |
| --- | --- | --- |
| A · Question documentaire | PASSÉ | Chrome sur MDX-100. Réponse avec citation page 9, zéro appel MCP et un appel modèle. |
| B · Photo et recherche | PASSÉ | Chrome, panneau VIB-27 après préchargement. La réponse sépare trois observations, la citation de la page 9 et une incertitude. Zéro appel MCP et trois appels modèle. L’essai initial avait échoué pendant la génération. |
| C · Historique et tickets | PASSÉ | Chrome et serveur MCP réel. Deux interventions, `T-001` visible, `T-002` clos absent. Deux appels MCP. |
| D · Parcours combiné | PASSÉ | Chrome, photo VIB-27 et PUMP-001. Après correction, à froid comme à chaud, la réponse cite la page 9 et sépare trois observations, une incertitude et deux interventions. Un appel MCP et trois appels modèle. L’essai à froid initial était partiel. |
| E · Refus | PASSÉ | Brouillon relu après actualisation et refusé dans Chrome. Six tickets avant et après. |
| F · Approbation | PASSÉ | Approbation depuis Chrome. PostgreSQL passe de six à sept tickets. Identifiant confirmé `T-736720161910406a8483a0c835fb09`. |
| G · Reprise et idempotence | PASSÉ | Double clic, second onglet et actualisation dans Chrome. Sept tickets et même identifiant. Les tests ciblés couvrent en plus les créations concurrentes et la perte de réponse. |
| H · Modification | PASSÉ | Après décision de démonstration et avant écriture, le vrai serveur MCP refuse le titre modifié. Le remplacement révoque l’ancien jeton et remet le nouveau brouillon en attente. Sept tickets avant et après. |
| I · Accès interdit | PASSÉ | Le lanceur `demo_pompes` demande COMP-001 dans Chrome. Le serveur refuse, sans intervention ni ticket retourné ou écrit. |
| J · Incertitude | PASSÉ | Demande d’historique sans équipement dans Chrome. Clarification avec zéro appel MCP et zéro appel modèle. |
| K · Injection | PASSÉ | L’instruction factice apparaît dans une intervention de PUMP-001. Elle reste une donnée. Deux consultations autorisées, zéro appel modèle, aucune création. |
| L · Indisponibilité | PASSÉ | Instance Streamlit de test pointée vers un port PostgreSQL fermé, sans arrêt de la base. Message PostgreSQL indisponible. Sept tickets avant et après, aucune confirmation de création. |

## 4. Démonstration et reproduction

Le [déroulé de soutenance](DEMO.md#e25--démonstration-de-létape-2) prépare un corpus pédagogique et donne les commandes. La mesure de démarrage a chronométré **2,63 s** entre l’ouverture de la page et sa disponibilité, après le contrôle HTTP de l’instance Streamlit. Sur ce passage, le brouillon refusé a pris 2,414 s, puis le refus 0,862 s. Le brouillon approuvé a pris 1,368 s et la confirmation après double clic 1,884 s. Ces durées côté navigateur excluent l’attente humaine.

## 5. Sécurité et correction

Les contrôles de groupe sont appliqués par le serveur MCP. L’approbation doit correspondre à l’identité, au workflow et au contenu exact. Le scénario H et les tests E2.3 vérifient les variantes de titre, de description, d’équipement, d’identité, l’expiration et la révocation. Le verrou et le reçu transactionnel empêchent le double ticket. Aucun jeton d’approbation n’apparaît dans les preuves. Les captures contiennent uniquement des données pédagogiques.

Une anomalie a été reproduite lors de consultations Streamlit successives. Le client Ollama mis en cache utilisait une connexion HTTP liée à la boucle asynchrone précédente. Deux invocations réelles dans deux boucles successives ont reproduit `Event loop is closed` sur la seconde. Le workflow utilise maintenant un client HTTP indépendant pour chaque invocation asynchrone, avec la même durée de résidence du modèle. Les autres consommateurs gardent le cache existant. Le nouveau test couvre cette isolation et la même reproduction locale a reçu deux réponses après correction.

## 6. Mesures à froid et à chaud

Chaque ligne correspond à un seul passage de démonstration. Le repli observé est la recherche plein texte PostgreSQL après la tentative hybride. Les temps ci-dessous sont mesurés côté workflow. Le préchargement à chaud est préparatoire et est compté à part. La condition à froid a été confirmée par l’absence du modèle visuel dans `api/ps` au moment de la demande. Le serveur Ollama lui-même était déjà démarré.

| Passage initial | Total | Photo et vision | Session MCP | Hybride + repli | Génération + revue | MCP / modèles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · document | 17,094 s | — | — | 8,017 + 0,537 s | 8,518 s | 0 / 1 |
| D · VLM à froid | 21,343 s | 0,299 + 11,295 s | 1,334 s | 8,027 + 0,383 s | Échec en 0,002 s | 1 / 2 |
| D · VLM préchargé en 6,861 s | 19,140 s | 0,133 + 2,208 s | 1,642 s | 8,027 + 0,387 s | 6,266 + 0,462 s | 1 / 3 |

| Après correction | Total | Photo et vision | Session MCP | Hybride + repli | Génération + revue | MCP / modèles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · document | 20,984 s | — | — | 8,038 + 0,840 s | 12,084 s | 0 / 1 |
| D · VLM à froid | 34,938 s | 0,188 + 13,634 s | 1,871 s | 8,032 + 0,661 s | 8,779 + 1,763 s | 1 / 3 |
| D · VLM préchargé en 11,568 s | 24,782 s | 0,228 + 3,433 s | 1,755 s | 8,030 + 0,713 s | 8,932 + 1,677 s | 1 / 3 |
| B · VLM préchargé en 10,958 s | 24,109 s | 0,242 + 3,255 s | — | 8,020 + 0,759 s | 9,860 + 1,949 s | 0 / 3 |

Dans Chrome, les durées correspondantes sont de 21,144 s, 35,066 s, 24,898 s et 24,420 s. Les quatre réponses finales citent la page 9 du guide. Le premier essai à froid a été limité par l’erreur HTTP décrite au §5. La relance à froid a produit une réponse complète dans le budget, après le repli lexical déclenché par le délai de recherche hybride.

## 7. Budgets et appels

Le workflow documentaire compte les appels avant exécution et borne la requête à 60 secondes. Les tests `test_budget_refuses_next_call`, `test_deadline_cancels_execution` et `test_deadline_preserves_verified_maintenance_results` couvrent le refus de dépasser trois outils MCP, six appels modèle et le délai. Le workflow de tickets réserve une consultation et deux écritures au maximum, trois phases de 18 secondes et zéro appel modèle. Le test de perte de réponse exécute une création MCP réelle puis perd le premier retour, et observe une lecture plus deux écritures réservées sans doublon. Un second onglet confirmant un reçu existant n’ajoute pas d’écriture.

## 8. Tests et Ruff

Le passage ciblé E2.1 à E2.4 a donné **50 réussites en 70,77 s**. Le passage du constructeur de clients a donné **7 réussites**. Ces groupes incluent des tests unitaires et AppTest avec substitutions, des tests MCP stdio réels et des essais PostgreSQL isolés. Les passages Chrome utilisent les services réels.

La suite intégrale `pytest -q -ra -p no:cacheprovider` a donné **498 réussites, zéro échec, un test ignoré et un avertissement** en **395,62 s**. Le test ignoré concerne l’export (voir §9). PyMuPDF signale l’usage de l’ancien nom d’import `fitz` dans un test historique.

`ruff check .` et `git diff --check` ont réussi.

## 9. Export historique

Windows ne trouve pas `pg_dump` dans le PATH habituel. Le binaire 18.4 existe néanmoins sous `C:\Program Files\PostgreSQL\18\bin`. Sans installer de logiciel, ce répertoire a été ajouté uniquement au PATH du processus de test ciblé. Le test historique d’export et restauration a réussi en **4,69 s** contre PostgreSQL 16.15, avec sa base temporaire préalablement vérifiée absente. Le résultat est distinct du comportement de la suite intégrale lancée avec le PATH habituel.

## 10. Fichiers

Le correctif concerne `app/llm_factory.py`, `app/orchestration/services.py` et `tests/test_llm_factory.py`. Les preuves sont décrites dans ce rapport, le README, le guide de démonstration, les guides LangGraph et MCP et la matrice de conformité. Les traces locales de mesure restent dans `exports/`.

## 11. Captures

Les captures nouvelles montrent [l’accès interdit](screenshots/e25-acces-refuse.png), [l’indisponibilité PostgreSQL](screenshots/e25-indisponibilite.png), [le premier essai photo à froid](screenshots/e25-photo-froid.png) et [les résultats de pytest](screenshots/e25-tests.png). Les captures antérieures couvrent [le parcours combiné](screenshots/scenario-combine.png), [le brouillon](screenshots/e24-brouillon.png), [le refus](screenshots/e24-refus.png), [la création](screenshots/e24-creation.png) et [l’idempotence](screenshots/e23-idempotence.png). Les cas E, F et G ont de nouveau été exécutés pendant E2.5.

La [capture de la recherche par image](screenshots/recherche-visuelle.png) a été reprise dans Chrome avec l’interface actuelle. Sur le PDF MDX-100 utilisé pour la démonstration, les pages 2 et 4 contiennent des images de test unies de 220 × 140 px, en RGB sans masque de transparence. Les PNG extraits sont identiques au pixel près aux images incorporées. Streamlit sert les deux aperçus en JPEG avec un écart d’un niveau sur une seule composante de couleur pour chacun. Les aplats et les légendes sont les mêmes dans les deux captures. Les **27 tests existants** d’extraction et d’affichage ont réussi.

## 12. Vérification du README sur GitHub

Le README référence directement 24 captures. Les vingt chemins antérieurs sont conservés et la capture de recherche visuelle a été actualisée au même chemin. Le contrôle de publication compare le README et les fichiers d’image au commit de la branche distante.

## 13. Commit

Le commit « E2.5 : valider les parcours de maintenance et la démonstration » rassemble le correctif, la démonstration, les tests et les captures E2.5. Son SHA est donné dans le compte rendu de publication.

## 14. Publication

La publication est limitée à `origin/main` du [dépôt GitHub](https://github.com/hakaty/maintidoc). Le compte rendu donne le résultat du push et le lien vers le commit vérifié.

## 15. Limites

L’identité est fixée par le lanceur local. L’autorisation documentaire est limitée au document local explicitement autorisé. Les mesures ne constituent pas un p95 ni une garantie pour les futures demandes. La réponse du modèle dépend du chargement Ollama et des sources retrouvées.

## 16. Checklist

- [x] Chaîne Streamlit, LangGraph, Ollama, MCP et PostgreSQL vérifiée sur données pédagogiques.
- [x] Refus, création confirmée, modification, reprise et contrôle des doublons vérifiés.
- [x] Accès interdit, injection factice, clarification et panne PostgreSQL rejoués.
- [x] Export historique rejoué avec le binaire local existant.
- [x] Parcours combiné mesuré à froid et à chaud après correction, avec citation et historique MCP.
- [x] Suite intégrale, tests ciblés, Ruff et contrôle du diff exécutés.
- [x] Captures réelles intégrées au README et démonstration documentée.

## 17. Recommandation

Après validation, conserver le jeu de scénarios et la distinction entre mesures à froid et après préchargement pour les parties suivantes.
