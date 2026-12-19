# Serveur MCP de maintenance — E2.1

Le serveur autonome utilise PostgreSQL 16 et le [SDK Python officiel MCP 1.30.0](https://pypi.org/project/mcp/1.30.0/). Le groupe de dépendances `maintenance` est facultatif pour la Partie I. La résolution avec Python 3.11 conserve les versions de Pydantic et HTTPX du projet.

## Lancement local

```powershell
python -m pip install -e '.[maintenance]'
docker compose up -d --wait db
python -m app.mcp.seed
$env:MAINTIDOC_MCP_USER_ID = 'demo_pompes'
python -m app.mcp.server
```

Un client MCP lance normalement la dernière commande en sous-processus, depuis la racine du projet. Il initialise la session puis utilise la découverte des outils avant de les appeler. Le transport [stdio](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports#stdio) réserve la sortie standard au JSON-RPC. Compose fournit la base et le processus MCP s’exécute sur l’hôte. La configuration lit `DATABASE_URL` et éventuellement `MCP_MAINTENANCE_SCHEMA`. Le schéma par défaut est `maintidoc_maintenance`. Le serveur ne démarre aucun service réseau.

## Identité et permissions

Le lanceur local de confiance fixe `MAINTIDOC_MCP_USER_ID` dans l’environnement du sous-processus. L’identité n’est pas lue dans les arguments des outils et l’absence d’identité entraîne un refus. Dans ce mode, la responsabilité d’associer l’identité au bon utilisateur appartient à l’opérateur qui contrôle le processus et ses accès système. Toute personne pouvant configurer son propre lanceur et accéder à la base peut choisir l’identité de démonstration. Ce mode est réservé à une instance locale isolée et aux données fictives.

Les jointures entre utilisateurs, groupes et équipements sont vérifiées pour chaque opération. Les consultations utilisent une transaction en lecture seule et des requêtes paramétrées. Les descriptions restent des données JSON, y compris la phrase d’injection factice du jeu de test. La préparation du contrat de création ne donne aucun accès en écriture. Les jetons arbitraires et vides sont refusés. La validation humaine sera traitée en E2.3.

## Schéma et données

Le script applique la migration 001 dans une transaction et mémorise sa version. Il initialise des enregistrements idempotents sans toucher aux tables vectorielles. Les clés étrangères relient `interventions` et `tickets` à `equipment` et aux utilisateurs fictifs. Les tables `memberships` et `equipment_grants` relient les deux groupes et les équipements.

| Jeu synthétique | Nombre |
| --- | ---: |
| Équipements | 6, dont 3 pompes et 3 compresseurs |
| Interventions | 12 |
| Tickets | 6, dont 3 ouverts, 1 en cours, 2 clos |
| Utilisateurs | 3 |
| Groupes | 2 |

`demo_pompes` accède aux pompes, `demo_compresseurs` aux compresseurs et `demo_supervision` aux deux familles. Toutes les références, interventions et identités sont pédagogiques et fictives.

## Contrat et exemples MCP

| Opération | Arguments d’exemple | Résultat pour demo_pompes |
| --- | --- | --- |
| get_equipment_history | `{"equipment_id":"PUMP-001"}` | Équipement Azur et ses deux interventions |
| get_open_tickets | `{"equipment_id":"PUMP-001"}` | T-001. T-002, clos, est exclu |
| create_ticket | `{"equipment_id":"PUMP-001","title":"Exercice","description":"Fiche fictive","approval_token":""}` | `approval_required`, aucune écriture |

La ressource MCP `maintenance://equipment` liste les équipements autorisés sans ajouter de quatrième outil. Les tickets « non clos » comprennent les statuts `open` et `in_progress`. Chaque résultat comporte `status`, `data`, `error` et `message`. Un utilisateur valide peut recevoir `not_found` ou `access_denied` selon le cas. Les erreurs PostgreSQL sont résumées par `internal_error`.

Pour reproduire une découverte et un appel depuis la racine du dépôt avec la configuration PostgreSQL du projet, utiliser ce client de vérification.

```python
import asyncio
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp.server"],
        env={"MAINTIDOC_MCP_USER_ID": "demo_pompes"},
    )
    async with stdio_client(server) as (incoming, outgoing):
        async with ClientSession(incoming, outgoing) as session:
            await session.initialize()
            print([tool.name for tool in (await session.list_tools()).tools])
            result = await session.call_tool("get_open_tickets", {"equipment_id": "PUMP-001"})
            print(result.structuredContent)


asyncio.run(main())
```

`python -m pytest -q tests/test_maintenance_mcp.py` reproduit ces appels avec le véritable client SDK, PostgreSQL et un schéma de test unique. Les enregistrements synthétiques de test sont conservés dans ce schéma pour respecter la consigne de préservation des données. Le [graphe E2.2](LANGGRAPH.md) utilise le client officiel en lecture seule et vérifie le contrat à la découverte. La suite complète conserve également les prérequis OCR du M10.
