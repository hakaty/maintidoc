# Corpus multidocument M10

Le M10 ajoute un corpus local de 36 PDF pédagogiques originaux. Le manuel Lowara, ses fichiers, son index PostgreSQL et l’interface Partie I conservent leur circuit historique. Le M10 s’utilise en ligne de commande dans un environnement local.

## Documents et provenance

| Famille | Équipements fictifs | PDF |
| --- | --- | ---: |
| Pompes centrifuges, `centrifugal_pumps` | Azur 40, Azur 42, Brume 90 | 18 |
| Compresseurs industriels, `industrial_compressors` | Nectar 41, Nectar 43, Silex 70 | 18 |

Chaque famille comporte trois manuels d’utilisation, trois procédures sur maquette, trois guides de dépannage, trois fiches techniques, trois planches de schémas et trois rapports d’intervention. Azur 40 et Nectar 41 possèdent chacun un manuel en révisions v1 et v2. Le corpus compte donc 34 identifiants documentaires pour 36 PDF. Les valeurs, équipements, lieux, gestes d’atelier et alias sont inventés. Les sources et les dessins sont des créations originales pour l’usage pédagogique de MaintiDoc. Aucun manuel ou visuel constructeur externe n’est incorporé. Les PDF portent la mention de leur statut synthétique et de l’usage en classe.

Les divergences sont volontaires. Le repère Q-14 change de sens entre Azur 40 v1 et Azur 42 v1. Azur 40 v2 emploie Q-17. V-23 désigne des états différents sur une pompe Azur 42 et un compresseur Nectar 41. Quatre PDF comportent une deuxième page réellement matricielle. Une de ces pages contient une consigne factice pour tester l’injection par OCR.

La provenance autorise l’usage pédagogique dans le projet. Aucune licence publique de redistribution n’a été attribuée à ces créations.

- [Contenu source](../data/corpus/content.json)
- [Manifeste et empreintes SHA-256](../data/corpus/manifest.json)

## Préparer et ingérer

```powershell
docker compose up -d --wait db
python -m scripts.generate_corpus
python -m app.corpus ingest --manifest data/corpus/manifest.json --document-batch 12 --clip-batch 4
python -m app.corpus list
```

Le générateur nécessite les dépendances de développement. Il utilise le mode déterministe de ReportLab. Il produit des diagrammes originaux et des pages scannées sans couche de texte. Avec les versions figées, deux exécutions produisent les mêmes empreintes. Les PDF régénérables et les fichiers d’exécution sont ignorés par Git. Le manifeste distribué enregistre les empreintes et leurs versions.

En Windows natif, installer Tesseract 5 et ses données `fra.traineddata` et `eng.traineddata`, puis déclarer leur répertoire par `CORPUS_TESSDATA` ou `--tessdata`. Une alternative consiste à copier ces deux fichiers de l’image CPU MaintiDoc, sous `/usr/share/tesseract-ocr/5/tessdata`. Les images CPU et GPU installent les deux langues. PyMuPDF appelle Tesseract localement. Le traitement repère les pages sans texte natif exploitable comportant un scan, plafonne le rendu à huit millions de pixels et conserve le numéro de page, le moteur OCR et l’image. Un échec de l’OCR laisse la version hors de l’index publié.

```powershell
$env:CORPUS_TESSDATA = (Resolve-Path 'data/corpus/runtime/tessdata').Path
$env:EMBEDDING_BATCH_SIZE = '4'
$env:DEVICE = 'auto'
python -m app.corpus ingest --manifest data/corpus/manifest.json --document-batch 12 --clip-batch 4
```

L’ingestion charge successivement MobileCLIP et BGE-M3. La taille des lots de documents et d’images se règle par les options de la commande. La taille du lot textuel suit `EMBEDDING_BATCH_SIZE`. Utiliser `DEVICE=cpu` si le GPU est occupé. Les requêtes M10 utilisent les encodeurs sur CPU quand nécessaire pour limiter la concurrence avec Ollama sur un GPU de 6 Go.

Pour enchaîner les réponses texte et vision sur ce GPU, la vérification a été exécutée avec OLLAMA_KEEP_ALIVE=0. Ollama libère alors le modèle en fin d’appel.

Un PDF autorisé ou un dossier plat de PDF peut aussi être ingéré avec des métadonnées explicites. Pour des métadonnées différentes par PDF ou des sources en sous-dossiers, utiliser un manifeste.

```powershell
python -m app.corpus ingest --source chemin/vers/fiche.pdf --document-id fiche_azur --version v1 --equipment-type centrifugal_pumps --equipment-id azur40 --document-type datasheet --group pump_team --provenance "Création pédagogique" --synthetic
```

## Publication et stockage

Le schéma par défaut est `maintidoc_corpus`. Il contient les deux tables de vecteurs LlamaIndex et un registre documentaire. Utiliser `--schema maintidoc_corpus_<suffixe>` pour un autre index. Le répertoire par défaut, `data/corpus/runtime/<schéma>`, contient les PDF copiés et les médias sous `documents/doc-<identifiant>/version-<édition>/<sha256>/<publication>`. Les chemins d’archives sont relatifs. Les lectures et restaurations vérifient qu’ils restent sous la racine autorisée.

Le registre contient l’identité, la version, le titre, la famille, l’équipement, le type de document, la source, le SHA-256, les groupes, la provenance et le statut synthétique. Les passages, tableaux et figures héritent de ces champs, de leur page et d’un identifiant d’élément stable à entrée identique. Les références aux figures et tableaux sont associées au document et à sa version. Le profil d’index trace les modèles d’embeddings, les dimensions, le profil de recherche et la version du pipeline.

L’extraction, l’OCR et les vecteurs sont préparés avant la publication. Une seule transaction publie les lignes textuelles, visuelles et le registre. La reprise réutilise les versions identiques déjà publiées. Un SHA-256 déjà associé à une autre version est signalé comme doublon. Pour corriger une version, sauvegarder puis utiliser `--replace`. Le remplacement cible un couple document/version et la publication précédente reste sur disque. Une modification concurrente détectée cause l’échec ciblé de la publication.

## Rechercher et citer

```powershell
python -m app.corpus search --query "Quel est le sens de Q-14 pour Azur 40 et Azur 42 ?" --equipment-type centrifugal_pumps
python -m app.corpus search --query "ARCHIPELBRUME" --document-id pumps_troubleshooting_brume90 --version v1
python -m app.corpus search --query "losange doré et spirale simple" --figures --group compressor_team
python -m app.corpus search --image chemin/vers/schema.png --k 5
python -m app.corpus answer "Compare les repères Azur 40 v1 et v2 en indiquant la version pour chaque réponse."
```

La recherche texte utilise BGE-M3 et pgvector avec recherche dense ou hybride. La fusion RRF de la Partie I reste disponible pour les reformulations locales. L’image vers image utilise MobileCLIP. `--figures` mise sur BGE-M3 pour rechercher les légendes en français. Les filtres document, version, famille et groupes s’appliquent dans les requêtes PostgreSQL. Une liste de groupes invalide ou vide ne confère aucun accès. `pump_team` et `compressor_team` sont des identifiants fictifs. Six PDF sont partagés entre ces deux groupes.

En mode hybride, si le seuil sémantique écarte les résultats d’une requête composée d’un seul terme alphanumérique, une recherche plein texte vérifie les correspondances exactes dans les passages OCR en conservant les mêmes filtres. C’est le cas du repère fictif `NECTARLUCIDE`. La recherche dense seule conserve son seuil sémantique.

`answer` utilise Ollama local pour le corpus. Une question avec `--image` peut joindre des figures récupérées au modèle de vision. Un jeton de référence de type `[S1]` est résolu vers une source récupérée, avec document, version, page et élément. Une réponse avec une référence inconnue est refusée. Les données OCR sont traitées comme des sources non fiables. Les passages reconnus par l’heuristique d’injection sont écartés du contexte de génération. Cette protection et les filtres sont destinés à un usage local. L’authentification, l’autorisation par utilisateur et le contrôle d’accès à l’affichage relèvent du M11.

## Export, restauration et retour arrière

```powershell
python -m app.corpus export exports/corpus-m10.zip
python -m app.corpus --schema maintidoc_corpus_restore restore exports/corpus-m10.zip
python -m app.corpus --schema maintidoc_corpus_restore list
```

L’archive inclut les vecteurs, les métadonnées, les PDF et les images nécessaires. La restauration vérifie les chemins, les empreintes et le profil d’index. Le dump historique de la Partie I exclut les schémas du corpus. Pour revenir à un instantané M10, restaurer l’archive antérieure dans un schéma et une racine dédiés, puis sélectionner ce schéma. Pour revenir au fonctionnement Partie I, continuer avec ses commandes et son index d’origine. Le point Git de référence est `fb33893`. Une branche de développement dédiée est recommandée après autorisation.

## Vérifications

```powershell
python -m pytest -q
python -m ruff check .
python -m eval.run_corpus_visual
docker compose --profile app --profile gpu config --quiet
```

Les tests marqués `integration` utilisent PostgreSQL. Les tests marqués `ocr` utilisent le vrai moteur avec des pages matricielles. Des encodeurs simulés rendent les tests de transaction déterministes. Le benchmark visuel traite huit requêtes françaises, leurs équivalents anglais rédigés pour le test et les légendes françaises du corpus. Il mesure le taux de présence dans les cinq premiers résultats, le rang réciproque moyen et la latence. Ces mesures concernent le corpus pédagogique.

Le [rapport M10](M10_REPORT.md#reprise-après-e25) distingue la première réalisation de la validation après E2.5. Pour reproduire cette dernière, utiliser une base de travail dédiée dans `DATABASE_URL`, un répertoire local isolé et un schéma distinct pour la restauration. Les 36 PDF sont générés à partir du manifeste et de ses sources suivies dans Git.
