<p align="center">
  <a href="https://amine-labscraft.github.io/telecom-fraud-detection/"><img src="docs/images/banniere.svg" alt="TelecomGuard : chaque événement est noté, puis classé normal, à vérifier ou fraude" width="100%"></a>
</p>

<p align="center">
  <a href="https://github.com/amine-LabsCraft/telecom-fraud-detection/actions/workflows/ci.yml"><img src="https://github.com/amine-LabsCraft/telecom-fraud-detection/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-3776AB" alt="Python 3.11 ou plus récent"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-green" alt="Licence MIT"></a>
</p>

<p align="center"><b>
  <a href="#démarrage-rapide">Installer</a> &nbsp;|&nbsp;
  <a href="https://amine-labscraft.github.io/telecom-fraud-detection/">Démo</a> &nbsp;|&nbsp;
  <a href="#résultats">Résultats</a> &nbsp;|&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;|&nbsp;
  <a href="#api">API</a> &nbsp;|&nbsp;
  <a href="#limites">Limites</a>
</b></p>

# TelecomGuard

Détection de fraude pour un opérateur télécom marocain : appels, SMS et mobile money. Le projet va de la simulation des données jusqu'au score en temps réel, par API ou par Kafka.

> [!NOTE]
> **Données synthétiques.** Aucun abonné réel n'est utilisé. Les résultats mesurent la méthode sur un trafic simulé. Ils ne prédisent pas la performance sur un vrai réseau.

### Un voyageur n'est pas un fraudeur

Le score suit le comportement, événement par événement. Celui du voyageur monte à son arrivée à Paris, puis retombe. Celui de la campagne de SMS franchit le seuil.

<p align="center">
  <img src="docs/images/score_anime.svg" alt="Deux courbes animées : le voyageur finit à 0,04, classé normal ; la campagne de SMS finit à 0,90, classée fraude" width="100%">
</p>

## Démo interactive

**[Ouvrir la démo dans le navigateur](https://amine-labscraft.github.io/telecom-fraud-detection/)**, sans rien installer.

Elle rejoue cinq scénarios avec les scores du modèle : lecture, pause et retour sur chaque événement. Son code HTML, CSS et JavaScript est dans [`docs/`](docs/index.html).

Pour noter **vos propres événements**, lancez le [tableau de bord](#démarrage-rapide), relié au modèle :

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

Une attaque compte plusieurs événements. Il suffit d'une alerte pour que l'analyste ouvre le dossier.

![Attaques détectées par type de fraude](docs/images/02_attaques_detectees.png)

### Fraudes jamais vues

Un classifieur ne reconnaît que ce qu'il a appris. Pour simuler une fraude nouvelle, chaque type est retiré de l'historique, puis recherché dans les semaines de test.

![Détection d'un type de fraude absent de l'historique](docs/images/03_fraude_inconnue.png)

L'ensemble d'anomalies rattrape toutes les attaques IRSF et une partie des autres. **Une SIM volée d'un genre nouveau passerait inaperçue** : son comportement ressemble trop à celui d'un client actif la nuit.

### Apport du graphe

GraphSAGE évalue chaque semaine le risque de chaque compte. Le même réseau, privé des liens entre comptes, sert de témoin : la précision moyenne passe de 0,81 à 0,91 grâce aux relations.

![Précision et rappel avec et sans les liens du graphe](docs/images/04_graphe.png)

## Architecture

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

Les scores de la démo et l'animation se régénèrent après un entraînement avec `python tools/build_demo.py`.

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

**Amine Ait Ali** : [GitHub](https://github.com/amine-LabsCraft), [portfolio](https://amine-aitali-5752.netlify.app/)

Projet sous [licence MIT](LICENSE).
