# Orchestration LangGraph et client MCP — E2.2

E2.2 s’utilise par la commande `python -m app.orchestration`. Les modes Simple et Agent de la Partie I gardent leurs points d’entrée. Le M10 reste suspendu. Le graphe compile un `StateGraph` sans checkpointer, et le client emploie le SDK MCP officiel sur stdio. [API du graphe LangGraph](https://docs.langchain.com/oss/python/langgraph/graph-api) · [Spécification stdio](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports#stdio)

## Graphe

```mermaid
flowchart TD
    S([Début]) --> V[Valider la requête]
    V --> A[Vérifier l’identité locale]
    A --> I[Analyser l’intention]
    I --> E[Identifier l’équipement]
    E -->|Image présente| P[Analyser l’image]
    E -->|Historique ou tickets| M[Consulter MCP en lecture]
    E -->|Question documentaire| D[Rechercher les documents]
    P -->|Contexte maintenance explicite| M
    P -->|Contexte documentaire| D
    M -->|Volet documentaire autorisé| D
    D -->|Preuves disponibles| G[Générer un projet de réponse]
    G -->|Réponse à vérifier| C[Vérifier les preuves]
    V -->|Entrée invalide| F[Finaliser]
    A -->|Identité absente| F
    E -->|Ambiguïté ou création demandée| F
    P -->|Image illisible ou ambiguïté| F
    M -->|Maintenance seule ou accès refusé| F
    D -->|Accès ou preuves manquants| F
    G -->|Clarification| F
    C --> F
    F --> T([Fin])
```

- L’intention est déterminée par le code à partir de la question. Les descriptions des historiques, les documents et les réponses des modèles restent hors du routage. La précision lexicale du routeur est limitée aux formulations reconnues.
- Pour l’historique et les tickets, un identifiant explicite est requis. Une photo ambiguë, deux identifiants, un équipement inexistant ou des preuves contradictoires entraînent une clarification.
- Les données MCP sont validées et rendues dans des champs dédiés. Elles ne sont pas envoyées aux modèles. Une erreur serveur peut laisser la partie documentaire s’exécuter. Un refus d’accès à l’équipement termine la requête.
- La récupération réutilise la recherche hybride et la recherche visuelle de la Partie I. Le filtre sur l’empreinte du manuel s’applique dans les requêtes texte et image. La branche combinée utilise les observations du VLM et la recherche hybride textuelle pour éviter un deuxième encodage de l’image. La branche image seule peut aussi utiliser MobileCLIP. La vérification associe les citations aux nœuds récupérés et demande au modèle de contrôler le soutien documentaire. Ce contrôle sémantique reste une aide.
- Sur le parcours de consultation E2.2, une demande de ticket s’arrête avec `approval_required` et oriente vers `ticket draft`. Le client de consultation autorise les deux outils de lecture.

## Identité et accès

Le lanceur local fixe `MAINTIDOC_MCP_USER_ID` hors de la question. Le serveur MCP applique ses propres droits pour chaque outil. Le lanceur décide aussi s’il autorise la consultation du PDF configuré pour la Partie I, via `MAINTIDOC_LOCAL_DOCUMENT_ACCESS=1`. La valeur par défaut est le refus d’accès au manuel. Le résultat ne suppose aucun lien entre les équipements fictifs du schéma de maintenance et le manuel de la Partie I.

Le workflow n’ouvre pas le corpus M10 et ne déduit aucun groupe à partir des métadonnées d’un document. L’authentification et l’autorisation documentaire multi-utilisateur complètes restent hors E2.2. Les seuls modèles servis au workflow sont sur un endpoint Ollama HTTP de bouclage. Les photos locales sont bornées puis redimensionnées avant leur analyse.

## Contrat et délais

L’état typé contient l’identifiant de requête, le contexte applicatif, la question, le chemin facultatif d’image, l’intention, l’équipement, les preuves, les observations, les données MCP, les erreurs et la réponse. La réponse Pydantic sépare `citations`, `uncertainties`, `clarification_question`, `proposed_action`, `references_mcp` et `execution_metadata`. Elle restitue les compteurs, la durée et les nœuds visités. `proposed_action` reste nul. L’état est éphémère et ne conserve pas d’image brute.

Les appels utiles sont comptés avant exécution. Le plafond est de trois appels d’outils MCP et six invocations LLM/VLM. Le handshake et la découverte MCP sont bornés mais séparés du nombre d’appels d’outils. La recherche BGE-M3 et MobileCLIP tourne dans un processus sans expansion par LLM. À l’échéance globale de 60 secondes, le graphe annule la requête et déclenche l’arrêt et la collecte des processus locaux. Le nettoyage peut ajouter un court délai. L’annulation du client HTTP ferme sa requête. L’arrêt immédiat d’un calcul interne déjà accepté par le démon Ollama est **NON VÉRIFIÉ**. Aucun appel supplémentaire n’est lancé après dépassement. La recherche suit les réglages DEVICE et EMBED_QUERY_DEVICE existants. Vision, récupération et génération s’exécutent successivement. La vision est libérée après son appel et le modèle texte est conservé brièvement pour la revue.

La recherche hybride dispose de 8 secondes. Si son processus ne répond pas ou échoue, il est fermé et la recherche plein texte PostgreSQL prend le relais, avec un plafond de 5 secondes. Le repli interroge le même index, en lecture seule, et filtre les candidats par l’empreinte du manuel avant classement. Les termes rares dans le document pèsent davantage que les mots courants. Dans le parcours combiné, la demande faite au manuel est séparée de la consultation MCP. Les observations visuelles complètent les termes de recherche.

Une citation mot pour mot demandée avec un début de phrase explicite est vérifiée directement dans le passage référencé. Si la revue ne peut pas établir le soutien d’une synthèse, le graphe demande une précision et peut restituer un extrait attribué au manuel. Les contradictions signalées conduisent à une demande de clarification.

Si une demande avec image ne débouche pas sur une réponse vérifiable, le graphe demande le code affiché et la référence du manuel, ou reprend la question de clarification validée. Les observations et la consultation MCP déjà réalisées restent disponibles. Les extraits non vérifiés sont écartés de cette réponse.

Les invocations modèle sont plafonnées individuellement à 22 secondes. Quand la génération ou la revue est indisponible, les extraits déjà récupérés peuvent être restitués avec leurs références exactes. À l’échéance globale, les observations et résultats MCP déjà vérifiés restent disponibles.

Les prompts versionnés sous `prompts/e2_2/` sont `visual_analysis_v1.yaml`, `answer_v1.yaml` et `evidence_check_v1.yaml`. Le routeur et les résultats MCP structurés ne nécessitent pas d’invocation de modèle. Les modes historiques conservent leurs prompts.

## Reproduire

```powershell
python -m pip install -e '.[orchestration]'
docker compose up -d --wait db
python -m app.mcp.seed
$env:MAINTIDOC_MCP_USER_ID = 'demo_pompes'
python -m app.orchestration "Quels sont les tickets ouverts de PUMP-001 ?"
$env:MAINTIDOC_LOCAL_DOCUMENT_ACCESS = '1'
python -m app.orchestration "Quels sont les quatre niveaux de danger utilisés dans le manuel ?"
python -m pytest -q tests/test_e22_workflow.py
python -m ruff check .
```

Pour la recherche locale, les poids BGE-M3 et MobileCLIP doivent déjà être disponibles dans le cache. Se reporter à la [démonstration](DEMO.md#scénarios-e22) et au [rapport E2.2](E2_2_REPORT.md) pour les résultats observés.

## E2.3 — Validation humaine d’un ticket

Le sous-workflow de création partage le point d’entrée CLI, l’identification explicite d’équipement, le client MCP et le mécanisme de budget du parcours de consultation. `prepare_ticket_draft` vérifie l’équipement au moyen d’une consultation MCP puis persiste le brouillon. Le nœud pur `human_review` appelle `interrupt` et expose le contenu exact. Après décision locale, `Command(resume=…)` reprend le même `thread_id`. `confirm_ticket` termine après un refus ou demande une création au serveur après une approbation vérifiée. [Interruptions LangGraph](https://docs.langchain.com/oss/python/langgraph/interrupts)

Le checkpointer PostgreSQL officiel conserve les checkpoints dans le schéma de maintenance. Il utilise la sérialisation restreinte et des appels psycopg synchrones délégués à des threads pour conserver le transport MCP asynchrone sous Windows. La table `ticket_workflows` conserve l’identité, le contenu exact, la décision, l’échéance et le reçu de la création. Un verrou de session empêche deux reprises simultanées sur un même workflow. `replace` révoque l’ancienne approbation puis ouvre un nouveau workflow soumis à décision.

Le brouillon réserve une consultation MCP. Deux tentatives d’écriture au maximum sont persistées pour permettre une reprise après une réponse perdue. Chaque phase automatique du graphe est plafonnée à 18 secondes, soit 54 secondes pour les trois phases d’un workflow. L’attente humaine se déroule après la fermeture du processus. Les commandes de consultation du brouillon sont séparées du graphe. La branche E2.3 effectue zéro appel modèle. [Rapport E2.3](E2_3_REPORT.md)

## E2.4 — Interface Streamlit de maintenance

La page **Maintenance** appelle `run_request` pour le parcours de consultation et `TicketWorkflow` pour les décisions. La photographie est réencodée sans métadonnées EXIF dans un fichier temporaire. Les observations visuelles, références documentaires et résultats MCP sont affichés dans des zones dédiées. Les modes Simple et Agent restent sur la page Assistant.

L’URL de reprise contient seulement l’identifiant stable du workflow. Chaque ouverture relit le checkpoint et vérifie l’identité et l’équipement auprès du workflow. La création n’est présentée comme confirmée qu’après retour structuré. Les reruns Streamlit n’exécutent aucune décision à eux seuls. Les verrous, l’approbation liée au contenu et le reçu transactionnel sont ceux d’E2.3. [Démonstration E2.4](DEMO.md#scénarios-e24-dans-streamlit)

## E2.5 — Vérification des consultations successives

Les consultations asynchrones créent un transport HTTP Ollama indépendant. La validation a reproduit une erreur de boucle fermée lors de la réutilisation du même client sur deux exécutions Streamlit. La durée de résidence du modèle Ollama et les budgets restent identiques. Les mesures distinguent la préparation de l’image, l’appel visuel, la session MCP, la recherche hybride, son repli lexical, la génération et la revue. [Rapport E2.5](E2_5_REPORT.md)
