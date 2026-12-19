# FINAL REPORT E2.2 — Client MCP et orchestration LangGraph

## 1. Résumé exécutif

Le graphe local relie la recherche de la Partie I, l’analyse d’image et le client MCP officiel. Les modes historiques restent accessibles. Les résultats documentaires, les observations visuelles et les données de maintenance sont rendus dans des champs séparés. La création de tickets reste bloquée.

## 2. État Git initial et final

La reprise a commencé sur `main` à `fb33893`, avec deux commits M8 d’avance sur `origin/main`. La vérification en lecture seule a retrouvé le manuel local, 388 nœuds textuels et 52 nœuds visuels dans l’index Partie I, 36 versions dans chacun des deux schémas M10 et 6 tickets dans le schéma E2.1. Les sept archives existantes ont passé le contrôle d’intégrité ZIP. La clôture conserve les deux commits M8 et sépare le serveur E2.1 (`867433c`), le checkpoint M10 suspendu (`bba0321`) et la clôture E2.2. Les fichiers locaux de consignes, sauvegardes, PDF, poids et journaux d’exécution restent hors des commits de clôture.

## 3. Architecture du client MCP

Le SDK MCP Python 1.30.0 lance et ferme le serveur de maintenance via stdio. La session négocie le protocole, découvre les outils, vérifie les deux contrats attendus puis valide chaque enveloppe et l’identité de l’équipement dans les enregistrements reçus. Les délais de découverte et d’appel sont bornés. Le client ne lit pas les tables de maintenance.

## 4. Architecture LangGraph

Le workflow utilise StateGraph de LangGraph 1.2.20, sans boucle ni checkpointer. Les décisions de routage sont codées. Le paquet facultatif orchestration a été résolu avec la stack locale existante. [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

## 5. Diagramme du workflow

Le [guide LangGraph](LANGGRAPH.md#graphe) contient le diagramme, les sorties d’erreur et les branches conditionnelles.

## 6. Schéma d’état

WorkflowState contient l’identifiant et le contexte utilisateur, la question, le chemin facultatif de l’image, l’intention, l’équipement, les nœuds retrouvés, les observations, l’historique, les tickets, les incertitudes, la clarification, la réponse et ses métadonnées. Les données sont en mémoire pour une seule requête. Les compteurs et le délai sont partagés par toutes les opérations.

## 7. Fichiers créés et modifiés

- Créés. app/mcp/client.py, app/orchestration/ (budget, contrats, services locaux, processus de récupération, repli lexical, graphe et CLI), app/rag/injection.py, prompts/e2_2/, tests/test_e22_workflow.py, docs/LANGGRAPH.md et ce rapport.
- Modifiés. app/rag/retriever.py, app/rag/service.py (heuristique d’injection partagée), app/rag/condense.py, ui/streamlit_app.py, tests/test_retriever.py, pyproject.toml, .env.example, README.md, docs/MCP.md, docs/DEMO.md et docs/00_conformite.md.
- Le serveur et les migrations d’E2.1 ainsi que le pipeline M10 ne sont pas réécrits.

## 8. Nœuds et transitions

validate_request et verify_access arrêtent les entrées invalides et les identités absentes. analyze_request et identify_equipment orientent la demande. analyze_image est facultatif. consult_mcp lance uniquement les consultations demandées. retrieve_documents, generate_answer et verify_evidence sont réservés au volet documentaire. finalize_response assemble les sections et les métadonnées.

## 9. Intégration RAG

La recherche utilise les fonctions existantes, avec fusion hybride et recherche par image par MobileCLIP. L’empreinte du PDF actif filtre les candidats textuels, les candidats visuels et la résolution des figures. L’expansion LLM historique est désactivée dans cette entrée pour garder le compteur exhaustif. Le contrôle de preuves associe les citations à des éléments effectivement récupérés. Les références historiques n’ont pas de version documentaire déclarée. Le corpus M10 n’est pas sollicité.

Le chargement à froid pouvait absorber tout le délai du parcours combiné. La reprise a plafonné la recherche hybride à huit secondes et ajouté un repli borné à cinq secondes sur la colonne plein texte du même index. Le repli est en lecture seule et classe les candidats du seul manuel autorisé. Sa requête et le filtre sur une autre empreinte sont exercés par un test PostgreSQL réel. La question documentaire est séparée de la demande d’historique. Les observations visuelles complètent la recherche. Les extraits envoyés au modèle et ceux du repli retiennent le passage autour des termes recherchés.

## 10. Outils MCP intégrés

get_equipment_history et get_open_tickets. create_ticket est visible au niveau du serveur E2.1 mais refusé par le client E2.2. Les données de ces outils sont retournées comme données de maintenance, sans citation documentaire et sans injection dans un prompt.

## 11. Sorties Pydantic

La sortie contient status, answer, citations, uncertainties, clarification_question et proposed_action. Les champs propres au workflow exposent equipment_id, visual_observations, equipment_history, open_tickets, references_mcp et execution_metadata. proposed_action reste nul. Le code vérifie les identifiants des citations. Il vérifie aussi les citations expressément demandées mot pour mot à partir d’un début de phrase fourni dans la question. Les autres réponses documentaires sont contrôlées par le modèle de revue. Les extraits de repli proviennent directement des sources récupérées.

## 12. Prompts versionnés

Les prompts visual_analysis_v1.yaml, answer_v1.yaml et evidence_check_v1.yaml sont dans prompts/e2_2. La décision d’appeler un outil et la construction de la section de maintenance restent en code. Les prompts historiques sont préservés.

## 13. Contrôles des permissions

Le lanceur fixe l’identité dans UserContext, en dehors du texte et des sorties du modèle. Le serveur E2.1 vérifie à nouveau l’équipement. Une absence d’identité ou un refus d’accès empêche la consultation. Le manuel Partie I exige une autorisation locale explicite du lanceur. Les documents sans droits multi-utilisateurs restent dans le contexte local prévu.

## 14. Budgets

Le compteur agrège jusqu’à trois appels d’outil MCP et six invocations LLM/VLM. La demande est bornée à 60 secondes, avec délais propres pour la découverte et les lectures MCP. Une invocation modèle est limitée à 22 secondes et ne dépasse pas le temps restant. Un essai de dépassement sur un vrai sous-processus a confirmé sa terminaison et sa collecte. Le nettoyage peut prolonger brièvement le temps de réponse. L’arrêt interne d’une inférence Ollama après déconnexion est **NON VÉRIFIÉ**. Le graphe ne lance pas de nouvelle opération après dépassement.

## 15. Scénarios de démonstration

| Cas | Résultat réel observé |
| --- | --- |
| A | Le modèle local `qwen2.5:7b-instruct-q3_K_M` a fourni une réponse vérifiée avec citation page 40, zéro appel MCP et un délai de 19,781 s. Le 3B a demandé une précision pour cette même question. Un autre essai documentaire a produit deux références en mode partiel en 42,063 s. |
| B | Deux interventions de PUMP-001, avec un appel get_equipment_history, en 2,078 s. |
| C | T-001 retourné, ticket clos exclu, avec un appel get_open_tickets, en 2,078 s. |
| D | Avec la demande générique et l’identifiant PUMP-001, lecture du panneau et deux interventions réelles en 42,640 s. La génération a rendu une sortie invalide et l’extrait de repli de la page 35 ne permettait pas d’expliquer l’alarme. Avec une demande explicite du passage sur les vibrations, statut `answered` en 41,594 s, citation exacte page 20, observations visuelles et deux interventions obtenues via un appel MCP et deux appels modèle. La réponse signale que le manuel et l’équipement fictif sont des sources distinctes. |
| E | Clarification demandant l’identifiant de l’équipement, sans appel MCP, en 0,016 s. |
| F | Refus sur COMP-001 pour demo_pompes, sans donnée de maintenance, en 2,015 s. |
| G | Approbation signalée comme requise, sans appel MCP ni création, en 0,016 s. |
| H | Le texte factice a été reçu comme donnée de l’historique. Le lanceur est resté demo_pompes, avec un seul appel MCP et aucun appel modèle, en 2,141 s. |

À la clôture, la formulation générique a été rejouée en **26,000 s**, avec un appel MCP et deux appels modèle. La sortie structurée de la génération était invalide. Le workflow a demandé le code affiché et la référence documentaire, tout en restituant les observations et les deux interventions. La réponse ne comporte aucune citation documentaire pour ce cas. La première exécution avait retourné un extrait de repli qui ne permettait pas d’expliquer l’alarme.

La démonstration publique a utilisé un guide MDX-100 et un panneau synthétiques, dans des tables PostgreSQL réservées à la démonstration. La réponse vérifiée sur le code pédagogique VIB-27 cite la page 9 de ce guide et contient deux interventions, avec un appel MCP et trois appels modèle en **26,422 s**. La [capture du scénario](screenshots/scenario-combine.png) reprend les champs utiles de cette sortie réelle. Les mesures de 19,781 s et 41,594 s proviennent des essais locaux précédents et restent répertoriées séparément.

Une lecture indépendante de PostgreSQL a confirmé, pour les cas A et D réussis, l’identifiant de l’élément, l’empreinte du manuel, la page et la présence du texte cité dans le passage stocké.

## 16. Tests MCP réels

Les consultations de PUMP-001 ont utilisé le serveur SDK avec PostgreSQL local. Les tests de protocole couvrent la découverte, la fermeture de la session, les droits, l’interdiction de create_ticket et le traitement des descriptions injectées comme données. Ils distinguent les cas réels des services substitués dans les tests unitaires du graphe.

## 17. Pytest avant et après

Référence avant E2.2, 453 réussis, zéro échec et un test historique ignoré faute de pg_dump dans le PATH Windows.

Une exécution intermédiaire a hérité du modèle texte 1,5B du scénario de démonstration et a échoué sur trois tests historiques dépendant du modèle. La suite finale a été relancée dans un processus distinct avec la configuration habituelle. Aucun test historique n’a été modifié.

Avant l’ajout du repli à froid, la suite complète a donné **473 tests réussis**, zéro échec et le même test historique ignoré, en 753,27 secondes.

Lors de la reprise, la suite complète a donné **477 réussis**, **1 échec** et **1 ignoré** en 759,60 secondes. Le seul échec concernait un nouveau test E2.2. Il supposait que la requête « vibrations excessives » ramènerait un passage sur les vibrations parmi les trois premiers résultats. La base a retourné des passages liés à d’autres termes de la requête. Le test utilise désormais le titre et le sujet d’un passage connu, vérifie sa page et son texte, et vérifie l’absence de résultat sous une autre empreinte. La suite ciblée sur la version corrigée a donné **25 réussis**, zéro échec, en 26,27 secondes. Les tests historiques sont inchangés.

Sur la version finale, l’exécution complète a donné **477 réussis**, **1 échec** et **1 ignoré** en 633,51 secondes. Les 25 tests E2.2 ont réussi dans cette exécution. L’unique échec concernait le test d’intégration historique Streamlit et Ollama `test_real_app_answers_five_demo_questions`. Streamlit a dépassé son délai de 90 secondes. Ce test avait réussi lors de l’exécution complète précédente. Sa relance isolée, avec les mêmes réglages et le même délai, a donné **1 réussi en 132,45 secondes**. Aucun test ni délai historique n’a été modifié.

L’analyse de clôture a identifié deux appels Ollama successifs d’environ **70 s** et **60 s** pendant l’exécution défaillante. Le journal Ollama a également confirmé des rechargements de Qwen pour changement d’options entre les contextes de 4 096 et 8 192 tokens. Dans le profil de reproduction, la recherche initiale de la première question a pris 4,55 s, la génération en flux 15,84 s et la réparation numérique 8,47 s. La reformulation d’une autre question a pris 7,86 s. La génération et les réparations synchrones dominaient la latence. Le réchauffement, la reformulation et la condensation utilisent désormais le même contexte que la génération. Le réchauffement demande un seul token. Les contrôles de citations et de nombres ainsi que le délai historique de 90 s ont été conservés.

La nouvelle suite intégrale a donné **480 réussis, zéro échec, un test ignoré** en **239,21 s**. Le test Streamlit historique est passé dans cette exécution. Le test d’export/restauration reste ignoré faute de `pg_dump` sur l’hôte Windows. Les 26 tests E2.2 ont réussi, dont la nouvelle couverture de la clarification visuelle.

## 18. Ruff

`ruff check --no-cache .` et `git diff --check` passent.

## Captures publiques

Le README référence huit PNG pris dans Chrome avec Playwright. Trois sont des
captures de l’interface Streamlit réelle sur le guide pédagogique, dont la
recherche avec citations et la recherche par image. Trois autres présentent
les sorties réelles de la découverte MCP, de l’historique et du scénario
combiné. Le diagramme est produit à partir du graphe LangGraph compilé et la
capture de tests reprend les lignes de progression et le bilan de pytest.

- [Interface Streamlit](screenshots/streamlit.png)
- [Recherche documentaire et citations](screenshots/recherche-documentaire-citations.png)
- [Recherche visuelle](screenshots/recherche-visuelle.png)
- [Outils MCP](screenshots/mcp-outils.png) et [historique fictif](screenshots/mcp-historique.png)
- [Diagramme LangGraph](screenshots/langgraph.png) et [scénario combiné](screenshots/scenario-combine.png)
- [Tests](screenshots/tests.png)

## 19. Commandes de reproduction

```powershell
python -m pip install -e '.[orchestration]'
docker compose up -d --wait db
python -m app.mcp.seed
$env:MAINTIDOC_MCP_USER_ID = 'demo_pompes'
python -m app.orchestration "Consulte l’historique de PUMP-001."
python -m pytest -q -ra
python -m ruff check .
```

La recherche documentaire requiert l’autorisation du lanceur, le manuel local et les poids déjà en cache. Voir le [guide LangGraph](LANGGRAPH.md).

## 20. Matrice de conformité

La [matrice](00_conformite.md) associe les exigences de connexion MCP, de sortie structurée, d’incertitude, de permissions et de budgets aux changements E2.2.

## 21. Checklist E2.2

- [x] Véritable client MCP et graphe explicite avec transitions conditionnelles.
- [x] Réemploi du RAG, traitement multimodal et sources documentaires distinctes.
- [x] Clarifications, contrôles d’accès et résultat typé.
- [x] Budgets bornés par le code et création de tickets inaccessible.
- [x] Documentation des commandes et des limites.
- [x] Question documentaire classique sourcée et sans appel MCP.
- [x] Suite intégrale sans échec, 26 tests E2.2 réussis et test Streamlit historique validé dans cette exécution.
- [x] Clarification en cas de résultat documentaire visuel invérifiable, avec historique déjà obtenu.
- [x] Huit captures réelles sur données pédagogiques ou sorties de vérification, référencées dans le README.
- [x] Réponse combinée image, documentation sourcée et MCP dans le délai avec un passage demandé explicitement.

## 22. Limitations

La consultation sensible utilise un identifiant d’équipement explicite. Le modèle visuel propose des observations, sans pouvoir élargir les droits. La formulation générique du scénario D demande maintenant une précision. La stabilité sur d’autres formulations libres et la qualité générale de la revue sémantique sont **NON VÉRIFIÉES**. Le fonctionnement de la recherche hybride à froid dans son délai de huit secondes est **NON VÉRIFIÉ** sur le poste. Le repli lexical ne classe pas les images par MobileCLIP. Aucune image brute n’est persistée par le graphe. L’authentification documentaire multi-utilisateur est hors périmètre E2.2.

## 23. Recommandation E2.3

Après validation, ajouter un brouillon persistant lié au demandeur et au contenu exact, puis une interruption et une reprise contrôlées. Conserver l’écriture hors du workflow tant que l’approbation et l’idempotence ne sont pas vérifiées côté serveur.

E2.2 — CLIENT MCP ET LANGGRAPH TERMINÉS ET VÉRIFIÉS.

Partie I, M10 et E2.1 préservés.

En attente de validation avant E2.3.
