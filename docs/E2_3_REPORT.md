# E2.3 — Tickets et validation humaine

## 1. Résumé exécutif

Le lanceur local prépare un brouillon de ticket sur un équipement fictif autorisé. LangGraph s’interrompt et présente le contenu exact. Une décision explicite permet de reprendre le même workflow. Le refus se termine sans création. L’approbation permet une création via une session MCP stdio et PostgreSQL.

## 2. État Git initial et final

Au départ, `main` et `origin/main` pointaient sur `c6f1450`. Le README local affichait directement les huit captures E2.2 et ce changement était encore absent de GitHub. `AGENTS.md` était local et non suivi, et `CLAUDE.md` était ignoré. Les sept archives préexistantes ont été retrouvées. Une lecture PostgreSQL a confirmé 388 nœuds texte et 52 nœuds image en Partie I, 36 versions en M10 et six tickets dans le schéma E2.1. M10 reste suspendu.

## 3. Architecture de la validation humaine

La commande `ticket draft` valide l’équipement et les champs saisis. Le brouillon conserve l’observation déclarée, les identifiants d’interventions MCP et l’incertitude sur le diagnostic. Les références documentaires restent vides quand la commande ne dispose pas de pièces vérifiées. Aucune inférence ni recherche de données privées n’est requise pour le brouillon local.

## 4. Interruption LangGraph

Le sous-workflow explicite reprend l’identification d’équipement, le client et les budgets du parcours de lecture. Il initialise le brouillon, appelle `interrupt` dans le nœud de revue et attend hors processus. La reprise utilise `Command(resume=…)` et le même `thread_id`. Le checkpointer PostgreSQL officiel persiste les états sérialisés. Un verrou de session empêche deux reprises simultanées du même workflow. [Documentation LangGraph](https://docs.langchain.com/oss/python/langgraph/interrupts)

## 5. Sécurité de l’approbation

Le lanceur local fixe l’identité dans l’environnement. Le serveur vérifie l’utilisateur et ses droits sur l’équipement à chaque appel. L’approbation associe l’identité, le workflow, l’équipement, le titre et la description exacts. Elle expire après dix minutes. La commande `replace` révoque l’ancien brouillon et soumet la nouvelle version à décision. Le jeton opaque reste dans la mémoire du client MCP. PostgreSQL conserve son empreinte et le graphe ne la transmet à aucun modèle. Le mécanisme s’appuie sur la confiance dans l’opérateur local et dans PostgreSQL.

## 6. Protection contre les doublons et budgets

Un verrou de ligne sérialise les créations pour le même workflow. L’insertion du ticket et l’enregistrement de son identifiant sont atomiques. Un rejeu retourne le même ticket. La reprise après perte de réponse utilise au plus une nouvelle tentative. La préparation réserve un appel MCP, puis le compte durable autorise au plus deux tentatives d’écriture. Chaque phase automatique est limitée à 18 secondes, pour un total de 54 secondes sur ces trois phases hors attente humaine. Le workflow effectue zéro appel modèle.

## 7. Fichiers créés et modifiés

Le code métier se trouve dans `app/orchestration/tickets.py`, `app/orchestration/ticket_cli.py` et `app/mcp/ticket_contract.py`. Le serveur, le client et le dépôt de données MCP intègrent la création vérifiée. Les tests dédiés sont dans `tests/test_e23_tickets.py`. Le README, les guides MCP, LangGraph et de démonstration ainsi que la matrice de conformité sont mis à jour.

## 8. Migrations PostgreSQL

La migration 002 ajoute `ticket_workflows`. La 003 ajoute `revoked_at`. Elles sont appliquées par le script versionné `app.mcp.seed`, dans le schéma configuré. `ticket init` prépare les tables du checkpointer dans le même schéma. Les tests lancent l’application dans une base PostgreSQL distincte. La démonstration utilise un schéma synthétique isolé. Les index de la Partie I et de M10 sont hors du chemin de migration.

## 9. Scénarios de démonstration

| Scénario | Résultat observé |
| --- | --- |
| Préparation de PUMP-001 | `awaiting_approval`, brouillon affiché avec deux références MCP, aucun ticket supplémentaire. |
| Refus | `rejected`, six tickets avant et après le refus. |
| Approbation | `created`, passage de six à sept tickets. Le serveur renvoie l’identifiant PostgreSQL. |
| Appel MCP répété | Les deux appels renvoient le même identifiant. `replayed` vaut successivement `false` et `true`. La base passe de sept à huit tickets. |

Le script de démonstration fournit des décisions de test par entrée standard à la vraie CLI, sur des données fictives. Les sorties sont capturées telles qu’exécutées. Le test de perte de réponse utilise un vrai serveur MCP et un adaptateur de test qui perd la première réponse après écriture.

## 10. Tests et Ruff

La référence publiée avant E2.3 était de 480 réussites, zéro échec et un test ignoré. La première vérification ciblée a exposé une erreur dans le nouveau test des refus qui tentait quatre appels dans une seule session limitée à trois. Les cas de refus utilisent maintenant des sessions distinctes et le test du budget conserve le contrôle dédié des relances. Ruff et `git diff --check` sont exécutés avant publication.

La suite intégrale a donné **489 réussites, zéro échec et un test ignoré en 732,18 s**, avec l’avertissement historique de dépréciation PyMuPDF. Les neuf tests E2.3 se composent de deux vérifications sans service MCP et de sept intégrations en base isolée, dont des sessions MCP réelles. Les simulations de panne restent cantonnées aux cas de coupure MCP et de perte de réponse. Ruff et `git diff --check` passent.

## 11. Test d’export

Le test d’export a été ignoré parce que `pg_dump` était absent du PATH Windows. Les tests historiques restent inchangés.

## 12. Captures E2.2

Les huit PNG sont conservés. Les huit chemins relatifs sont intégrés directement sous « Vérification E2.2 ». Après le push du commit de présentation, le README et les huit fichiers ont été vérifiés via HTTPS sur GitHub.

## 13. Captures E2.3

- [Demande, brouillon et attente](screenshots/e23-brouillon.png)
- [Refus sans création](screenshots/e23-refus.png)
- [Approbation et création MCP](screenshots/e23-approbation.png)
- [Idempotence d’un deuxième appel](screenshots/e23-idempotence.png)
- [Bilan de la suite pytest complète](screenshots/e23-tests.png)

## 14. README

Le README présente le scénario démontré, affiche les captures sans sections repliées et renvoie vers les commandes et ce rapport.

## 15. Commits

Le commit `2ca3eeb9bd9a82f195a3e26fca7e1cefbcd44e36` affiche directement les huit captures E2.2. Le commit qui contient ce rapport enregistre E2.3. Les fichiers locaux de consignes restent hors des commits.

## 16. Publication

La branche de publication est `main` sur [GitHub](https://github.com/hakaty/maintidoc). Le rapport de clôture remis à l’utilisateur fournit le SHA distant vérifié et le résultat de la vérification des liens et des images.

## 17. Checklist

- [x] Brouillon structuré et contenu exact affiché.
- [x] Interruption, persistance, décision humaine et reprise.
- [x] Refus sans création et création réelle via MCP après validation.
- [x] Liaison à l’identité, au contenu, à la durée et révocation après remplacement.
- [x] Une seule création pour les appels répétés et concurrents.
- [x] Budgets appliqués et parcours de consultation préservé.
- [x] Quatre captures fonctionnelles obtenues à partir des sorties réelles.
- [x] Suite pytest intégrale, Ruff et contrôle Git vérifiés. Capture du bilan intégrée au README.

## 18. Limites et travaux restants

Le lanceur local ne constitue pas une authentification de production. Les brouillons persistent dans le schéma de maintenance. La démonstration utilise un lancement explicite en CLI et aucun document externe. Une indisponibilité prolongée peut épuiser les deux tentatives d’écriture. Toute réponse perdue après consommation du dernier appel est récupérable à partir du reçu PostgreSQL tant que l’approbation reste valide.

## 19. Recommandation pour E2.4

Raccorder la revue aux sorties structurées du lanceur et conserver le serveur MCP comme point unique de création. Présenter à l’écran le contenu exact, la décision et l’état de reprise du même workflow.
