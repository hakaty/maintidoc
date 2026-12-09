# Script de démonstration — MaintiDoc (Partie I)

Durée cible : 7 à 10 minutes. Ordre exact des clics/questions, réponse
attendue (issue d'une exécution réelle), et ce qu'il faut dire au
professeur. Tous les chiffres sont des résultats observés sur cette
machine, pas des garanties.

## Avant la démo (checklist)

1. **Ne pas toucher aux autres projets Docker** de la machine (ne pas les
   arrêter, ne pas les modifier).
2. Démarrer Docker Desktop si l'app tourne en conteneur, sinon lancer
   l'app native (`python -m streamlit run ui/streamlit_app.py`).
3. S'assurer qu'Ollama tourne (`ollama serve` ou déjà démarré) et que le
   modèle `qwen2.5:7b-instruct-q3_K_M` est présent (`ollama list`).
4. Fermer les autres applications gourmandes en GPU (jeux, autre
   inférence) pour éviter un partage de VRAM (GPU 6 Go).
5. Lancer `python -m scripts.demo_warmup` 1 à 2 minutes avant la démo
   (charge BGE-M3/MobileCLIP/LLM et pose une question test) — la première
   question posée en direct sera alors rapide.

## Plan B (si quelque chose échoue en direct)

- Si le GPU/Ollama est indisponible : repasser en mode **Simple** plutôt
  qu'Agent (plus rapide, moins de dépendance au modèle).
- Si Docker est indisponible : utiliser l'app **native** (déjà testée,
  voir `docs/setup.md`).
- Garder les captures `docs/design/screenshots/` ouvertes dans un onglet à
  part, pour montrer le résultat même si une requête live est trop lente.

## Déroulé

### 1. Upload du PDF dans Streamlit (~1 min)

- Aller sur la page **Document**.
- Cliquer **« Importer un autre PDF »**, sélectionner un PDF (même déjà
  indexé : le flux reste visible).
- **Dire** : « Le PDF est analysé via LlamaIndex -- un `BaseReader`
  personnalisé qui s'appuie sur PyMuPDF pour le texte, les tableaux et les
  images, puis indexé en embeddings (BGE-M3 pour le texte, MobileCLIP pour
  les images) dans PostgreSQL/pgvector. »

### 2. Question en mode Agent, avec sa trace (~2 min)

- Basculer le sélecteur de mode sur **Agent**.
- Poser : *« Que faut-il faire si le dispositif de protection à courant
  différentiel résiduel (RCD) s'est déclenché et que l'unité ne s'allume
  pas ? »*
- **Réponse attendue** (observée) : une procédure en plusieurs étapes
  citant `[p. 35, tableau]`, en ~27 s, avec 1 recherche d'outil visible
  dans « Raisonnement de l'agent · 1 recherche(s) ».
- **Dire** : « L'agent LangChain décide lui-même quel outil interroger
  (texte, tableaux, figures) avant de répondre -- c'est l'architecture
  principale demandée par le sujet : Streamlit → agent LangChain → outils
  + recherche vectorielle PGVector → LLM. »

### 3. Question en mode Simple, puces de citation + « Voir le passage » (~1,5 min)

- Repasser en mode **Simple**.
- Poser : *« Quelle classe de résistance à la compression le béton
  doit-il avoir ? »*
- **Réponse attendue** : *« Le béton doit avoir une classe de résistance à
  la compression de C12/15 [p. 20]. »* en ~17 s, avec une puce de
  citation cliquable `p. 20`.
- Cliquer **« Voir le passage »** pour montrer le texte source reformaté.
- **Dire** : « Le mode Simple est le chemin rapide/vérifié -- une seule
  recherche hybride (vecteur + texte intégral français) puis une
  génération, avec vérification automatique des citations et des
  nombres cités. »

### 4. Question pictogramme, avec le tableau complet (~1,5 min)

- Poser : *« Quel pictogramme de sécurité signale un risque d'atmosphère
  explosive ? »*
- **Réponse attendue** : description du pictogramme « EX » citant
  `[p. 5, tableau]`, en ~3 s.
- Ouvrir la source pour montrer le tableau complet des pictogrammes.
- **Dire** : « Les tableaux sont extraits cellule par cellule (grille
  PyMuPDF), pas juste en texte brut -- important pour les manuels
  techniques qui mélangent prose et tableaux de pictogrammes. »

### 5. Recherche par image, acceptée puis rejetée (~1,5 min)

- Page **Recherche par image**.
- Uploader `data/test_photos/images.jpg` (photo de pompe Lowara).
- **Résultat attendu** : correspondance confiante, page 1, score ≈ 0,860.
- Uploader une photo clairement non liée (ex.
  `data/test_photos/2021-article-pompes-lowara-serie-scuba.jpg`).
- **Résultat attendu** : rejet, score ≈ 0,477 (sous le seuil 0,64).
- **Dire** : « Les seuils (0,64 / 0,76) sont calibrés sur un jeu de 51
  images de figures perturbées + 66 images hors domaine, jamais devinés --
  voir `app/config.py` et `docs/NOTE_TECHNIQUE.md` §7. »

### 6. Page Document, métriques (~1 min)

- Revenir sur **Document** : montrer le nombre de passages/tableaux/
  figures indexés et, si présent, le tableau de qualité (évaluation).
- **Dire** : « Ces chiffres viennent directement du manifeste
  d'indexation et des résultats JSON d'évaluation -- jamais ressaisis à
  la main, conformément à la règle du professeur sur les mesures
  observées. »

## Résumé pour le professeur (1 phrase par étape)

1. Upload PDF → extraction LlamaIndex/PyMuPDF → embeddings → pgvector.
2. Agent LangChain → sélection d'outils → réponse citée avec trace.
3. Mode Simple → recherche hybride → réponse vérifiée (citations + nombres).
4. Tableau structuré → réponse exacte avec contexte complet.
5. Recherche image → CLIP → seuils calibrés, 3 zones (confiant/à vérifier/rejeté).
6. Métriques réelles (indexation + évaluation), jamais inventées.
