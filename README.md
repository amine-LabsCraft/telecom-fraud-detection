<p align="center">
  <a href="https://amine-labscraft.github.io/telecom-fraud-detection/"><img src="docs/images/banniere.svg" alt="TelecomGuard, trouver le fraudeur dans la foule : des événements passent sous un scanner et les fraudes ressortent en rouge" width="100%"></a>
</p>

<p align="center">
  <a href="https://github.com/amine-LabsCraft/telecom-fraud-detection/actions/workflows/ci.yml"><img src="https://github.com/amine-LabsCraft/telecom-fraud-detection/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-3776AB" alt="Python 3.11 ou plus récent"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-green" alt="Licence MIT"></a>
</p>

<p align="center"><b>
  <a href="#à-vous-denquêter">Enquêter</a> &nbsp;|&nbsp;
  <a href="https://amine-labscraft.github.io/telecom-fraud-detection/">Démo</a> &nbsp;|&nbsp;
  <a href="#résultats">Résultats</a> &nbsp;|&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;|&nbsp;
  <a href="#démarrage-rapide">Installer</a> &nbsp;|&nbsp;
  <a href="#api">API</a> &nbsp;|&nbsp;
  <a href="#limites">Limites</a> &nbsp;|&nbsp;
  <a href="#auteur">Auteur</a>
</b></p>

# TelecomGuard

Sur un réseau mobile, il y a des voyageurs, des insomniaques, des entreprises pressées et quelques fraudeurs. TelecomGuard cherche les derniers sans déranger les autres : il note chaque appel, chaque SMS et chaque transaction mobile money en quelques millisecondes.

Les barres de la bannière sont de vrais scores du modèle. Plus une barre est haute, plus l'événement est suspect.

> [!NOTE]
> **Données synthétiques.** Aucun abonné réel n'est utilisé. Les résultats mesurent la méthode sur un trafic simulé d'opérateur marocain. Ils ne prédisent pas la performance sur un vrai réseau.

## À vous d'enquêter

Vous êtes analyste antifraude et quatre dossiers arrivent sur votre bureau. Faites votre choix, **puis** ouvrez le verdict du modèle.

### Dossier 1 : le grand écart

> À 9 h, un numéro appelle depuis Casablanca. À 15 h 50, le même numéro appelle depuis Paris.

<details>
<summary><b>Fraude ou client ordinaire ? Voir le verdict</b></summary>
<br>

**Client ordinaire.** Il a pris l'avion. Le score monte à l'arrivée, reste sous le seuil, puis retombe.

<img src="docs/images/dossier_traveller.svg" alt="Score du voyageur : maximum 0,21, aucune alerte" width="100%">

[Rejouer ce dossier dans la démo](https://amine-labscraft.github.io/telecom-fraud-detection/?scenario=traveller)

</details>

### Dossier 2 : quarante minutes

> À 17 h, un numéro appelle un proche depuis Casablanca. À 17 h 40, il envoie des SMS à des inconnus depuis Paris.

<details>
<summary><b>Fraude ou client ordinaire ? Voir le verdict</b></summary>
<br>

**Fraude : c'est un SIM swap.** Personne ne parcourt 1 900 km en 40 minutes. Quelqu'un d'autre utilise le numéro, et l'alerte part dès le premier SMS.

<img src="docs/images/dossier_swap.svg" alt="Score du SIM swap : alerte à l'événement 2 sur 8" width="100%">

[Rejouer ce dossier dans la démo](https://amine-labscraft.github.io/telecom-fraud-detection/?scenario=swap)

</details>

### Dossier 3 : l'insomniaque

> À 2 h du matin, une ligne appelle un numéro en Guinée. Puis elle recommence toutes les six minutes, douze fois.

<details>
<summary><b>Fraude ou client ordinaire ? Voir le verdict</b></summary>
<br>

**Fraude aux numéros surtaxés (IRSF).** La ligne est piratée et chaque minute d'appel rapporte au fraudeur. L'alerte part au deuxième appel.

<img src="docs/images/dossier_irsf.svg" alt="Score des appels surtaxés : alerte à l'événement 2 sur 12" width="100%">

[Rejouer ce dossier dans la démo](https://amine-labscraft.github.io/telecom-fraud-detection/?scenario=irsf)

</details>

### Dossier 4 : les faux jumeaux

> Deux numéros envoient des SMS à la chaîne : le premier toutes les 20 secondes, le second toutes les 40 secondes. L'un des deux est honnête.

<details>
<summary><b>Lequel est le fraudeur ? Voir le verdict</b></summary>
<br>

**Le premier.** C'est une campagne d'hameçonnage. Le second est une entreprise qui prévient ses clients.

C'est aussi un piège pour le modèle. Il soupçonne les deux au sixième message, puis il innocente l'entreprise après quatre fausses alertes. Voilà pourquoi la décision finale revient à un humain.

<img src="docs/images/dossier_sms.svg" alt="Score de la campagne de SMS frauduleux : alerte à l'événement 6 sur 40, score final 0,90" width="100%">

<img src="docs/images/dossier_company.svg" alt="Score de l'entreprise : fausse alerte pendant 4 événements, score final 0,15" width="100%">

Rejouer dans la démo : [la campagne](https://amine-labscraft.github.io/telecom-fraud-detection/?scenario=sms) ou [l'entreprise](https://amine-labscraft.github.io/telecom-fraud-detection/?scenario=company)

</details>

## Et sur tout le trafic de test ?

Quatre dossiers choisis ne prouvent rien. Voici les appels et SMS des trois dernières semaines, que le modèle n'avait jamais vues :

<table align="center">
  <tr>
    <td align="center" width="260"><h3>51 sur 56</h3>attaques signalées<br>au moins une fois</td>
    <td align="center" width="260"><h3>0,86 %</h3>des événements légitimes<br>signalés à tort</td>
    <td align="center" width="260"><h3>7,4 ms</h3>de calcul médian<br>par événement</td>
  </tr>
</table>

Le détail, avec les points faibles, est dans les [résultats](#résultats).

## Démo interactive

**[Ouvrir la démo dans le navigateur](https://amine-labscraft.github.io/telecom-fraud-detection/)**, sans rien installer. Elle rejoue six scénarios avec les scores du modèle : lecture, pause et retour sur chaque événement. Son code HTML, CSS et JavaScript est dans [`docs/`](docs/index.html).

Pour noter **vos propres événements**, [installez le projet](#démarrage-rapide) et ouvrez son tableau de bord, relié au modèle :

![Tableau de bord TelecomGuard](docs/images/tableau_de_bord.jpg)

## Ce que fait le projet

- **Il note chaque événement** à partir des 24 dernières heures du compte : volume, contacts, déplacements, destinations, retraits d'argent.
- **Il combine trois approches** : un classifieur pour les fraudes connues, un ensemble de détecteurs d'anomalies pour les comportements inédits, un réseau de neurones sur graphe pour les comptes liés entre eux.
- **Il rend une décision en trois niveaux** : `NORMAL`, `SUSPICIOUS` (à vérifier par un analyste) ou `FRAUD`, avec des signaux lisibles.
- **Il utilise le même code** pour calculer les variables à l'entraînement et en production. Un test vérifie que les deux donnent les mêmes valeurs.

## Résultats

Les modèles apprennent sur les semaines 1 à 8, les seuils sont fixés sur les semaines 9 et 10, et les mesures portent sur les semaines 11 à 13. Tous les chiffres viennent de [`docs/metrics.json`](docs/metrics.json).

| Flux de test | Événements | Taux de fraude | ROC-AUC [IC à 95 %] | Précision moyenne (AP) [IC à 95 %] |
|---|---:|---:|---:|---:|
| Appels et SMS | 23 567 | 3,9 % | 0,969 [0,954 ; 0,982] | 0,802 [0,684 ; 0,881] |
| Mobile money | 11 444 | 1,6 % | 0,985 [0,976 ; 0,993] | 0,843 [0,800 ; 0,885] |

Voici ce que verrait une équipe antifraude sur les appels et SMS :

| Alertes | Précision | Rappel | Faux positifs |
|---|---:|---:|---:|
| `FRAUD` | 83,0 % | 65,4 % | 0,54 % |
| `FRAUD` ou `SUSPICIOUS` | 76,6 % | 69,7 % | 0,86 % |
| Trois règles simples, pour comparaison | 57,8 % | 45,5 % | 1,34 % |

![Courbes précision-rappel](docs/images/01_precision_rappel.png)

### Attaques détectées

Chaque point est une attaque des semaines de test. Il s'allume si au moins une alerte a été levée, car une seule suffit pour que l'analyste ouvre le dossier.

<p align="center">
  <img src="docs/images/attaques.svg" alt="75 attaques sur 80 repérées : IRSF 13 sur 13, mobile money 16 sur 16, complices par appels 8 sur 8, complices par transferts 8 sur 8, SIM volée 10 sur 11, SIM swap 15 sur 18, campagne de SMS 5 sur 6" width="100%">
</p>

### Fraudes jamais vues

Un classifieur ne reconnaît que ce qu'il a appris. Pour simuler une fraude nouvelle, chaque type est retiré de l'historique, puis recherché dans les semaines de test.

![Détection d'un type de fraude absent de l'historique](docs/images/03_fraude_inconnue.png)

L'ensemble d'anomalies rattrape toutes les attaques IRSF et une partie des autres. **Une SIM volée d'un genre nouveau passerait inaperçue** : son comportement ressemble trop à celui d'un client actif la nuit.

### Les complices se trahissent par leurs liens

Pris un par un, les comptes d'un réseau de fraude semblent presque ordinaires. Reliés, ils dessinent une boucle où l'argent tourne.

<p align="center">
  <img src="docs/images/reseau.svg" alt="Schéma animé : six comptes bleus deviennent rouges quand la boucle d'argent qui les relie apparaît" width="100%">
</p>

GraphSAGE évalue chaque semaine le risque de chaque compte. Le même réseau, privé des liens entre comptes, sert de témoin : la précision moyenne passe de 0,81 à 0,91 grâce aux relations.

![Précision et rappel avec et sans les liens du graphe](docs/images/04_graphe.png)

## Architecture

Suivez un appel de dix minutes vers la Guinée, du réseau jusqu'à la décision :

<p align="center">
  <img src="docs/images/trajet.svg" alt="Schéma animé : l'appel est comparé à son historique sur 24 heures, reçoit un score de 0,887 du classifieur et de 0,256 des détecteurs d'anomalies, puis la décision FRAUD" width="100%">
</p>

C'est l'[exemple de l'API](#api), avec ses vrais scores. Voici maintenant toute la machine, de l'entraînement aux alertes :

```mermaid
flowchart LR
    S[Simulateur] --> F[Variables sur 24 h]
    F --> C[Classifieur]
    F --> A[Ensemble d'anomalies]
    F --> G[GraphSAGE hebdomadaire]
    C & A & G --> M[(Modèle enregistré)]

    K[Kafka : événements] --> W[Worker]
    H[Client HTTP] --> P[API FastAPI]
    M --> W & P
    W --> L[Kafka : alertes]
    P --> D[Tableau de bord]
    P --> R[Prometheus]
```

| Composant | Rôle |
|---|---|
| Classifieur | Arbres boostés (`HistGradientBoostingClassifier`). Il décide `FRAUD`. |
| Ensemble d'anomalies | Isolation Forest, One-Class SVM et autoencodeur PyTorch, appris sur le trafic légitime. Il peut ajouter `SUSPICIOUS`. |
| GraphSAGE | Risque hebdomadaire du compte, renvoyé à titre d'information. Il ne change pas la décision. |

## Démarrage rapide

Deux commandes suffisent une fois le projet installé : `train`, puis `serve`.

<p align="center">
  <img src="docs/images/terminal.svg" alt="Terminal animé, extraits : telecomguard train affiche les scores, telecomguard serve démarre l'API sur le port 8000" width="100%">
</p>

### Avec Python

Il faut Python 3.11 ou plus récent.

```bash
git clone https://github.com/amine-LabsCraft/telecom-fraud-detection.git
cd telecom-fraud-detection
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -e ".[dev]"

telecomguard train               # environ une minute sur un PC récent
telecomguard serve               # http://127.0.0.1:8000/dashboard
```

### Avec Docker

```bash
docker compose up --build
```

Compose entraîne le modèle, puis démarre l'API, le worker, Kafka et Prometheus. Pour envoyer des événements dans Kafka et lire les alertes :

```bash
docker compose exec api telecomguard produce --limit 5000 --rate 200
docker compose exec kafka /opt/kafka/bin/kafka-console-consumer.sh \
  --bootstrap-server localhost:9092 --topic telecom.fraud.alerts --from-beginning
```

## API

| Méthode | Chemin | Usage |
|---|---|---|
| `POST` | `/score/event` | Noter un appel, un SMS ou une session de données |
| `POST` | `/score/batch` | Noter jusqu'à 1 000 événements, dans l'ordre chronologique |
| `POST` | `/score/transaction` | Noter une transaction mobile money |
| `GET` | `/fraud/network/{user_id}` | Comptes liés pendant la dernière semaine d'entraînement |
| `GET` | `/monitoring/drift` | Écart entre le trafic reçu et les données d'entraînement (PSI) |
| `GET` | `/health`, `/metrics` | État du service et métriques Prometheus |
| `GET` | `/docs` | Documentation interactive |

```bash
curl http://127.0.0.1:8000/score/event -H "Content-Type: application/json" -d '{
  "timestamp": "2025-03-10T10:00:00Z",
  "caller_id": "+212661000001",
  "receiver_id": "+2241234567",
  "country_code": "GN",
  "call_duration_sec": 600
}'
```

Extrait de la réponse :

```json
{
  "fraud_score": 0.887,
  "anomaly_score": 0.256,
  "decision": "FRAUD",
  "triggered_rules": ["IRSF_DESTINATION"],
  "account_risk": null
}
```

**Temps de calcul** mesuré sur un PC à 16 processeurs logiques, hors réseau : 7,4 ms en médiane et 11,6 ms au 99e centile par événement isolé, environ 21 000 événements par seconde en lot.

## Fraudes simulées

<details>
<summary><b>Voir les six types de fraude et les cas difficiles</b></summary>
<br>

| Type | Comportement |
|---|---|
| IRSF | Une ligne piratée appelle des numéros surtaxés à l'étranger |
| SMS frauduleux | Campagne d'hameçonnage, parfois ralentie pour rester discrète |
| SIM swap | Le numéro de la victime apparaît soudain ailleurs |
| SIM volée | Rafale d'appels nocturnes vers des inconnus |
| Réseau de complices | Des comptes s'appellent et font tourner l'argent entre eux |
| Mobile money | Des victimes envoient de l'argent à une mule, qui le retire vite |

Le trafic légitime contient des cas difficiles : voyageurs, clients qui appellent l'étranger, entreprises qui envoient des SMS en nombre, travailleurs de nuit. Sans eux, une seule règle suffirait et les scores n'auraient aucun sens. Les hypothèses métier sont décrites dans [`docs/fraud_patterns.md`](docs/fraud_patterns.md).

</details>

## Configuration

<details>
<summary><b>Voir les variables d'environnement</b></summary>
<br>

| Variable | Défaut | Rôle |
|---|---|---|
| `DATA_DIR` | `data` | Données simulées |
| `MODELS_DIR` | `models` | Modèle entraîné |
| `REPORTS_DIR` | `reports` | Métriques et figures |
| `KAFKA_BOOTSTRAP_SERVERS` | `localhost:9092` | Adresse de Kafka |
| `KAFKA_CONSUMER_GROUP` | `telecomguard-scorer` | Groupe du worker |

</details>

## Structure

<details>
<summary><b>Voir les fichiers du projet</b></summary>
<br>

```text
src/telecomguard/
├── simulate.py      population, trafic légitime et fraudes
├── features.py      variables calculées événement par événement
├── detectors.py     classifieur et ensemble d'anomalies
├── graph.py         graphes hebdomadaires et GraphSAGE
├── scoring.py       seuils, décision et signaux
├── evaluate.py      mesures sur les semaines de test
├── figures.py       graphiques du rapport
├── train.py         chaîne d'entraînement
├── schemas.py       validation des entrées
├── api.py           service HTTP et tableau de bord
├── stream.py        producteur et worker Kafka
├── monitoring.py    dérive des données
└── cli.py           commandes train, serve, produce, worker
```

Après un entraînement, `python tools/build_demo.py` régénère la démo, la bannière et les dossiers. `python tools/build_visuals.py` redessine les animations des résultats, du trajet et du terminal à partir de `docs/metrics.json`.

</details>

## Tests

```bash
pytest
ruff check . && ruff format --check .
```

Le test Kafka de bout en bout a besoin d'un broker. Il s'active avec `KAFKA_TEST_SERVERS=localhost:9092`. La CI le lance sur un vrai Kafka, puis démarre toute la pile Docker et suit un événement jusqu'à l'alerte.

## Limites

- **Le simulateur fixe la difficulté.** Les fraudes de test suivent les mêmes scénarios que celles d'entraînement. Un vrai fraudeur s'adapte, et les attaques de test sont peu nombreuses (de 6 à 18 par type).
- **L'historique est en mémoire.** Un redémarrage efface les 24 dernières heures. L'API et le worker ont chacun leur historique, et chacun doit tourner en un seul exemplaire. Pour monter en charge, il faut un stockage partagé.
- **L'API n'a pas d'authentification.** Placez-la derrière une passerelle avant toute exposition sur Internet.
- **Une alerte n'est pas une preuve.** Bloquer une ligne doit rester une décision humaine.
- **Des données réelles sont personnelles.** Leur usage au Maroc relève de la loi 09-08 et de la CNDP.

## Auteur

Dernier dossier : qui a construit tout ça ?

<p align="center">
  <a href="https://amine-aitali-5752.netlify.app/"><img src="docs/images/auteur.svg" alt="Fiche animée de l'auteur : Amine Ait Ali, Data &amp; AI Engineer, élève-ingénieur à l'ENSA Khouribga, basé à Casablanca" width="100%"></a>
</p>

**D'autres pistes à suivre :**

| Projet | En une phrase |
|---|---|
| [LotGuard](https://github.com/amine-LabsCraft/lotguard) | Contrôler la qualité de lots CSV avec des contrats YAML |
| [MCP-RAG-Server](https://github.com/amine-LabsCraft/MCP-RAG-Server) | Connecter Claude Desktop à une base de données et à des documents internes, en local |
| [Spotify Data Pipeline](https://github.com/amine-LabsCraft/spotify-data-pipeline) | Suivre des données Spotify de bout en bout avec Azure et Databricks |

Une question, une idée ou un scénario de fraude à ajouter ? [Ouvrez une issue](https://github.com/amine-LabsCraft/telecom-fraud-detection/issues).

### Affaire classée

Quatre pièces à conviction restent au dossier. Cliquez pour les examiner.

<p align="center">
  <a href="https://amine-aitali-5752.netlify.app/"><img src="docs/images/piece_portfolio.svg" alt="Pièce A : Portfolio" width="49%"></a>
  <a href="https://github.com/amine-LabsCraft"><img src="docs/images/piece_github.svg" alt="Pièce B : GitHub" width="49%"></a>
  <a href="https://www.linkedin.com/in/amine-data-engineer"><img src="docs/images/piece_linkedin.svg" alt="Pièce C : LinkedIn" width="49%"></a>
  <a href="LICENSE"><img src="docs/images/piece_licence.svg" alt="Pièce D : Licence MIT" width="49%"></a>
</p>

<p align="center"><sub>Conçu par <a href="https://github.com/amine-LabsCraft">Amine Ait Ali</a>, sous <a href="LICENSE">licence MIT</a>.</sub></p>
