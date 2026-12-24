# Serveur MCP de maintenance — E2.1 à E2.3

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

Les jointures entre utilisateurs, groupes et équipements sont vérifiées pour chaque opération. Les consultations utilisent une transaction en lecture seule et des requêtes paramétrées. Les descriptions restent des données JSON, y compris la phrase d’injection factice du jeu de test. En E2.3, le serveur accepte une création uniquement après vérification d’une approbation locale liée au contenu exact. Les jetons arbitraires et vides sont refusés.

## Schéma et données

Le script applique les migrations versionnées dans une transaction. La migration 001 définit les données de maintenance. La 002 ajoute `ticket_workflows` et la 003 ajoute la date de révocation. Les clés étrangères relient les interventions et tickets aux équipements et utilisateurs. Les tables vectorielles restent dans leurs schémas respectifs.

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

`python -m pytest -q tests/test_maintenance_mcp.py` reproduit ces appels avec le véritable client SDK, PostgreSQL et un schéma de test unique. Le [graphe E2.2](LANGGRAPH.md) conserve son client de consultation et vérifie le contrat à la découverte. La suite complète conserve également les prérequis OCR du M10.

## Création approuvée et idempotence

L’appel conserve les quatre champs `equipment_id`, `title`, `description` et `approval_token`. Après décision humaine, le lanceur obtient un jeton opaque aléatoire lié à un workflow. Seule son empreinte est enregistrée. Le serveur vérifie de nouveau l’identité et les droits, compare les trois champs à la chaîne près et vérifie l’échéance PostgreSQL de dix minutes. La CLI et les checkpoints ne présentent jamais le jeton.

PostgreSQL verrouille la ligne du workflow pendant l’écriture. Le ticket et son identifiant de retour sont enregistrés dans la même transaction. Le premier appel retourne `replayed=false`. Un appel répété ou concurrent retourne le même identifiant avec `replayed=true`. L’identifiant du workflow constitue la clé d’idempotence côté serveur. Le jeton permet de retrouver la ligne sans modifier la signature MCP. Les tests de création utilisent une base PostgreSQL isolée. [Rapport E2.3](E2_3_REPORT.md)

Dans la page **Maintenance** E2.4, l’identité est toujours fixée par le lanceur Streamlit. La saisie du navigateur, les réponses modèles et les résultats MCP ne peuvent pas modifier cette identité. La page appelle le workflow E2.3 pour toute décision. Le serveur reste responsable de l’autorisation et de l’écriture. [Rapport E2.4](E2_4_REPORT.md)

La validation E2.5 rejoue l’accès entre groupes, le filtrage d’un ticket clos, le refus d’un contenu modifié, le remplacement du brouillon, le rejeu d’une approbation et l’indisponibilité PostgreSQL. Les décomptes de démonstration sont relevés dans un schéma isolé. [Rapport E2.5](E2_5_REPORT.md)
