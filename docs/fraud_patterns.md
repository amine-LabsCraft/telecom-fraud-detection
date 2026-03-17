# Telecom Fraud Patterns — Morocco Mobile Context
**Operator Context:** Maroc Telecom / Orange Maroc
**Document Version:** 1.0
**Last Updated:** 2026-03-16
**Classification:** Internal — Fraud Intelligence

---

## Overview

This document defines the operational fraud hypothesis framework for the mobile fraud detection AI system. Each fraud typology is characterized by its behavioral signature, observable signals in CDR and transaction data, graph-level network anomalies, and the recommended detection strategy. All thresholds are calibrated for the Moroccan mobile market.

**Fraud Priority Matrix:**

| Fraud Type | Financial Impact | Detection Difficulty | Priority |
|---|---|---|---|
| IRSF / Toll Fraud | Very High | Medium | P0 |
| SIM Swap | High | High | P0 |
| SMS Phishing | Medium | Low | P1 |
| Fraud Ring / Collusion | Very High | Very High | P0 |
| Mobile Money Abuse | High | Medium | P1 |
| Stolen SIM Activity | Medium | Low | P1 |

---

## 1. SIM Swap Fraud (Social Engineering + Porting Attacks)

### 1.1 Behavioral Signature

SIM swap fraud involves an attacker convincing the operator's customer service (via social engineering) or exploiting porting processes to transfer a victim's phone number to an attacker-controlled SIM card. Post-swap, the attacker uses the hijacked number for OTP interception (banking, mobile money), account takeovers, and fraud. In Morocco, Orange Money and CIH Bank OTPs are primary targets.

**Attack Lifecycle:**
1. **Reconnaissance:** Attacker gathers victim's personal information (CNIE number, address) via social media or phishing
2. **Social Engineering:** Call center agent tricked into issuing replacement SIM (or insider collusion)
3. **Porting Request:** Fraudulent number porting to attacker's preferred operator
4. **Exploitation Window (0–4 hours):** Rapid OTP capture, mobile money draining, banking access

### 1.2 Observable Signals (CDR / Transactions)

**Pre-swap Indicators:**
- Customer service call from number not matching registered voice pattern
- Geolocation mismatch: CDR location in Casablanca, CS call from foreign IP
- Multiple SIM replacement requests within 30 days (>2 = high risk)
- MSISDN porting request preceded by account inquiry calls

**Post-swap Indicators (T=0 is swap event):**
- `IMEI_change_flag = True` — new device fingerprint on same MSISDN
- `country_code` change (victim in Morocco, attacker may roam)
- Zero incoming calls/SMS in first 30 minutes (attacker silences victim)
- Sudden burst of OTP-related SMS received (banking keywords: "code", "OTP", "validation")
- Mobile money transfer attempt within 2 hours of swap
- New cell tower registration far from historical home location (>50km in <1h)

**CDR Features:**
```
imei_change_delta_hours < 2
new_cell_tower_distance_km > 50
sms_received_with_otp_keywords_count_1h > 3
money_transfer_within_2h_of_imei_change = True
historical_location_entropy_drop > 0.7
```

### 1.3 Graph Signal (Network Anomaly)

- **Victim node** becomes isolated: existing caller network disconnects (friends/family can't reach)
- **Attacker node** shows: high in-degree in new community, no prior connection to victim's social graph
- **Community detection:** Victim shifts from dense Moroccan community to sparse or foreign community
- **Temporal graph:** Edge weights between victim and regular contacts drop to 0 within hours of swap

```
graph_community_change_flag = True
edge_weight_drop_to_existing_contacts > 90%
new_incoming_edge_count_1h > 5 (OTP senders)
```

### 1.4 Detection Strategy

**Rule Engine (T+0 to T+5 min):**
- IMEI change + new country + mobile money attempt → BLOCK + alert
- IMEI change + >3 OTP SMS within 1h → FLAG for human review

**ML Layer:**
- Autoencoder: High reconstruction error on post-swap behavioral features
- GNN: Structural anomaly — node loses community membership abruptly

**Response Actions:**
- Automatic SIM lock for 4 hours pending verification
- Push notification to registered email/backup number
- Mandatory in-person re-identification at agency

---

## 2. SMS Phishing Campaigns (Bulk Sender Behavior)

### 2.1 Behavioral Signature

Fraudulent SMS campaigns originate from compromised SIM cards or bulk SMS accounts. In Morocco, attackers impersonate Bank Al-Maghrib, Maroc Telecom, Orange Maroc, or government services (CNSS, DGI). The goal is credential harvesting, premium rate number subscription, or malware distribution. A single fraudulent SIM card can send 500–2000 SMS in under 30 minutes before operators detect and block.

**Campaign Patterns:**
- **Spray campaigns:** Broadcast identical message to sequential MSISDNs (+212XXXXXXXXX incrementing)
- **Targeted phishing:** Custom SMS to high-value targets (business accounts)
- **Subscription fraud:** SMS containing short code opt-in links (premium services)

### 2.2 Observable Signals (CDR / Transactions)

**Primary Signals:**
- `sms_count_5min > 50` — hard threshold for bulk detection
- `unique_receiver_ratio_1h > 0.95` — near-zero repeat contacts (pure broadcast)
- `sms_to_voice_ratio > 20` — almost exclusively SMS traffic
- `receiver_msisdn_sequential_pattern = True` — incrementing number sequences
- `avg_sms_interval_sec < 3` — machine-speed sending (human minimum ~5 sec)
- `sms_content_homogeneity_score > 0.85` — identical or near-identical content

**Secondary Signals:**
- Sender SIM age < 7 days (fresh SIM for campaign)
- Recharge via anonymous channel (Casahwani, corner shop) within 24h of campaign
- No incoming calls/SMS (purely outbound — no social network)
- Night-time sending (01:00–05:00 Moroccan time) for lower detection visibility

**CDR Features:**
```
sms_last_5min > 50
unique_contacts_1h > 200
sms_to_voice_ratio > 20
avg_inter_sms_gap_sec < 3
sender_sim_age_days < 7
```

### 2.3 Graph Signal (Network Anomaly)

- **Star topology:** Single sender → hundreds of receivers, no reciprocal edges
- **No clustering:** Clustering coefficient ≈ 0 (no mutual connections among receivers)
- **Out-degree explosion:** Node out-degree > 99th percentile within 1h window
- **Receivers are strangers:** No prior edge between sender and receivers

```
out_degree_1h > 100
clustering_coefficient < 0.01
reciprocal_edge_ratio < 0.02
star_pattern_score > 0.90
```

### 2.4 Detection Strategy

**Rule Engine (Real-time, Kafka):**
- `sms_count_5min > 50` → immediate BLOCK + alert
- `unique_receivers_1h > 100 AND sms_to_voice_ratio > 15` → FLAG

**ML Layer:**
- IsolationForest: Detects extreme outlier in SMS velocity feature space
- Autoencoder: High reconstruction error on sending pattern features
- Content analysis: TF-IDF similarity clustering of SMS content (batch process)

**Response Actions:**
- Rate limiting: Cap at 10 SMS/5min for flagged accounts
- Content hash blacklisting for campaign fingerprints
- Blacklist propagation to interconnect partners

---

## 3. International Revenue Share Fraud (IRSF / Toll Fraud)

### 3.1 Behavioral Signature

IRSF is the highest-revenue fraud type globally. Attackers generate artificial traffic to premium international numbers, sharing revenue with the foreign number owner. In Morocco, high-risk destinations include: Guinea-Conakry (+224), Cuba (+53), Latvia (+371), Somalia (+252), Comoros (+269), and Pacific islands. Attackers compromise PBX systems, use SIM farms, or exploit roaming agreements to generate calls that incur international termination fees paid to criminal partners.

**IRSF Variants:**
- **SIM Farm IRSF:** Hundreds of SIMs calling same international premium number 24/7
- **PBX Hacking:** Corporate PBX compromised, routes calls to premium numbers after hours
- **Wangiri (One-Ring):** Missed call provokes callback to premium number

### 3.2 Observable Signals (CDR / Transactions)

**Primary Signals:**
- `country_code IN ['GN', 'CU', 'LV', 'SO', 'KM', 'PG', 'SB']` — high-risk IRSF destinations
- `international_call_ratio_24h > 0.8` — almost all traffic is international
- `call_duration_pattern: long_calls = True` — IRSF requires call connection (revenue per minute)
- `calls_to_same_international_number > 5` within 1h (SIM farm pattern)
- `night_international_burst = True` — peak activity 22:00–04:00 (evades human review)
- `call_cost_mad_1h > 500` — sudden high international billing

**Secondary Signals:**
- Caller has no prior international call history (first international call ever)
- Multiple callers from same cell tower calling same foreign number (SIM farm colocation)
- Round call durations (1min, 2min — auto-dialer precision)
- No SMS/data usage, pure voice calls (automated system, not human)

**CDR Features:**
```
international_call_ratio > 0.8
high_risk_country_flag = True
calls_last_hour > 10
avg_call_duration_sec IN [55-65, 115-125] (round minutes)
unique_international_destinations_24h < 3 (concentrated)
```

### 3.3 Graph Signal (Network Anomaly)

- **Bipartite cluster:** Group of Moroccan numbers (SIM farm) all connecting to 1–3 international numbers
- **High edge weight concentration:** Most traffic weight on very few international destination edges
- **No reciprocal international edges:** International numbers never call back
- **Temporal clustering:** All edges appear simultaneously (coordinated activation)

```
shared_international_destination_count > 5_callers_same_number
reciprocal_international_call_ratio < 0.01
bipartite_cluster_score > 0.85
temporal_edge_synchronization_score > 0.7
```

### 3.4 Detection Strategy

**Rule Engine (Real-time):**
- `high_risk_country + international_call_ratio > 0.8` → BLOCK + alert to wholesale team
- `5+ callers to same international number within 1h` → SIM farm alert

**ML Layer:**
- IsolationForest: Detects anomalous international traffic patterns
- GNN: Bipartite cluster detection (SIM farm community)
- Cost-based scoring: Weight anomaly score by estimated financial exposure

**Response Actions:**
- Real-time international call barring for flagged MSISDNs
- Wholesale team escalation within 15 minutes (revenue protection SLA)
- Interconnect partner notification for number blacklisting

---

## 4. Abnormal Mobile Money Transfers (Orange Money / Cash Plus Patterns)

### 4.1 Behavioral Signature

Mobile money fraud in Morocco exploits Orange Money (Maroc Telecom), Cash Plus, and Wafacash platforms. Fraud patterns include: mule account chains, smurfing (splitting large transfers into smaller ones below monitoring thresholds), and account takeover transfers followed by rapid cash-out. The 5000 MAD threshold is significant as it triggers enhanced monitoring in most platforms.

**Mobile Money Fraud Patterns:**
- **Account Takeover + Drain:** Compromised credentials → transfer all balance → instant cash-out
- **Smurfing:** Split large amount into multiple sub-5000 MAD transfers across mule network
- **Mule Chain:** A→B→C→D→cash_out (layering, making tracing harder)
- **Merchant Fraud:** Fake merchant receiving payments for non-existent goods

### 4.2 Observable Signals (CDR / Transactions)

**Primary Signals:**
- `amount_mad > 5000 AND time_to_cashout_minutes < 120` — high-value rapid drain
- `transaction_frequency_1h > 10` — unusual transaction pace
- `unique_counterparties_1h > 5` — distributing to multiple recipients
- `daily_volume_mad > 3x_30day_avg` — sudden volume spike
- `transfer_round_amount = True` — exact round amounts (1000, 2000, 5000 MAD) = automated
- `geolocation_mismatch = True` — transaction from location different from historical

**Secondary Signals:**
- Dormant account (no activity >30 days) suddenly transfers large amount
- Multiple accounts transferring to same beneficiary within 24h (mule targeting)
- Cash-out at agent in different city from sender's home location
- Device fingerprint change before large transfer (account takeover)

**Transaction Features:**
```
amount_mad > 5000
minutes_to_cashout < 120
daily_volume_mad > 3 * rolling_30d_avg_volume_mad
unique_counterparties_24h > 10
dormancy_days > 30 AND amount_mad > 1000
```

### 4.3 Graph Signal (Network Anomaly)

- **Layering chain:** Linear chain A→B→C→D with rapid sequential transfers (same hour)
- **Mule hub:** One node receives from many senders, then drains outward (high in-degree + high out-degree)
- **Temporal velocity:** Chain transactions all within 2-hour window
- **Amount conservation:** Amount at each node ≈ amount in minus small fee (tracing = easy but volume makes manual review hard)

```
chain_length > 3
chain_completion_time_hours < 2
mule_hub_in_degree > 10 AND out_degree > 5
amount_conservation_ratio > 0.95
```

### 4.4 Detection Strategy

**Rule Engine (Real-time):**
- `amount > 5000 AND first_transaction_from_device = True` → HOLD for 15 minutes + SMS confirmation
- `transfer + cashout_within_2h + amount > 3000` → FLAG + call center alert

**ML Layer:**
- Autoencoder: Anomalous transaction velocity/amount patterns
- GNN: Chain and hub pattern detection in transaction graph
- Time-series LSTM (future): Sequence-based account behavior modeling

**Response Actions:**
- Transaction hold (up to 24h for amounts >10,000 MAD)
- Mandatory agent verification for cash-out > 5,000 MAD
- AML report filing for confirmed cases (Bank Al-Maghrib requirement)

---

## 5. Stolen SIM Sudden Activity Spikes

### 5.1 Behavioral Signature

Stolen or resold SIMs that previously belonged to legitimate users exhibit a distinct "cold start + spike" pattern. The new fraudulent user has no behavioral continuity with the legitimate user — the call patterns, geography, timing, and contacts are entirely different. This differs from SIM swap because the physical SIM is stolen/resold, not ported.

**Theft Scenarios:**
- Physical phone theft (common in Casablanca, Marrakech tourist areas)
- Resale of expired SIM cards from informal market (Derb Ghallef)
- Employer accessing employee's work SIM

### 5.2 Observable Signals (CDR / Transactions)

**Primary Signals:**
- `behavioral_continuity_score < 0.2` — all new contacts, new location, new time patterns
- `geo_distance_from_home_km > 100` — using SIM far from registered address
- `contact_overlap_with_historical_30d = 0` — zero overlap with prior social graph
- `activity_gap_days > 7 AND sudden_call_spike = True` — dormant then suddenly heavy usage
- `imei_change = True AND new_imei_device_class_mismatch` — SIM moved to different device class

**Secondary Signals:**
- All calls to unfamiliar country codes (stolen SIM used for IRSF)
- Recharge immediately after activity starts (fraudster tops up stolen SIM)
- Short call durations to many contacts (test calls to verify SIM works)
- No data usage (thief only using voice/SMS, not familiar with apps)

**CDR Features:**
```
behavioral_continuity_score < 0.2
contact_overlap_7d < 0.05
activity_gap_before_spike_days > 7
geo_home_deviation_km > 50
imei_change_flag = True
```

### 5.3 Graph Signal (Network Anomaly)

- **Graph discontinuity:** Node's edges completely change — old edges disappear, new edges to unknown nodes appear
- **Community switch:** Node moves from established community to isolated or criminal community
- **Historical anchor loss:** No connections to nodes present in the 30-day historical graph

```
historical_contact_retention_rate < 0.05
community_membership_change = True
new_edge_ratio_7d > 0.95
```

### 5.4 Detection Strategy

**Rule Engine:**
- `activity_gap > 7 days AND location_change > 100km AND IMEI_change` → suspicious alert
- `behavioral_continuity_score < 0.15` → account review queue

**ML Layer:**
- Autoencoder: Feature profile inconsistency with account's historical distribution
- GNN: Structural discontinuity score — measures how different current graph neighborhood is from historical

**Response Actions:**
- Customer verification call before allowing continued usage
- Block international calls until verified
- Flag for next-day human review

---

## 6. Fraud Rings and Collusion Networks

### 6.1 Behavioral Signature

Fraud rings are the most sophisticated fraud type — coordinated groups of 5–50 accounts working together to generate fraudulent revenue or launder money. In Morocco, rings typically operate from specific geographic areas (Hay Mohammadi in Casablanca, Sidi Moumen) with insider operator access. Detection requires graph analysis — individual accounts appear normal but exhibit coordinated anomalies.

**Ring Structures:**
- **Hub-and-spoke:** One orchestrator coordinates multiple mules
- **Mesh network:** All accounts interconnected (high clustering coefficient)
- **Rotating roles:** Accounts take turns being "sender" and "receiver" in cycles

### 6.2 Observable Signals (CDR / Transactions)

**Primary Signals:**
- **Synchronized timing:** Multiple accounts in ring call/transact within seconds of each other
- **Cycling amounts:** Small amounts cycle through ring members (A→B→C→A pattern)
- **Shared infrastructure:** Same cell tower, same device batch (IMEI prefix), same recharge agent
- `inter_ring_call_frequency > 90%` — ring members call each other almost exclusively
- `amount_cycling_detection = True` — same amount appears at multiple nodes
- `coordinated_activity_score > 0.8` — statistical test for coordination

**Secondary Signals:**
- All accounts registered within same 30-day window (batch activation)
- All accounts recharged from same agent_id (money distribution hub)
- All accounts make international calls to same destination (coordinated IRSF)
- SIM cards purchased together (same point of sale, sequential ICCID numbers)

**CDR/Transaction Features:**
```
ring_member_call_ratio > 0.9
amount_cycling_period_hours < 24
synchronized_activity_p_value < 0.01
shared_cell_tower_count > 3
batch_registration_flag = True
```

### 6.3 Graph Signal (Network Anomaly) — PRIMARY DETECTION METHOD

This is where Graph Neural Networks provide decisive advantage over classical ML.

**Graph Structure of a Fraud Ring:**
- **High clustering coefficient** within ring (0.7–1.0 vs. legitimate avg 0.15)
- **Dense subgraph:** Ring forms near-clique with high internal edge density
- **Low external connectivity:** Few edges outside the ring (isolated community)
- **Betweenness centrality concentration:** Hub accounts show very high betweenness

**GNN Detection Signals:**
- GraphSAGE node embeddings of ring members cluster together in latent space
- Community detection (Louvain) reveals unnaturally dense communities
- Temporal graph: Ring community fully forms within 72 hours (suspicious rapid cohesion)
- Edge weight distribution: Almost all weight internal to community (no external commerce)

```
internal_edge_density > 0.6
clustering_coefficient > 0.5
community_external_edge_ratio < 0.15
betweenness_concentration_gini > 0.7
ring_formation_speed_hours < 72
temporal_synchronization_entropy < 0.3
```

### 6.4 Detection Strategy

**Rule Engine (Insufficient alone — needs ML):**
- `>3 accounts same cell tower + same international destination` → suspicious cluster
- `amount cycling A→B→C→A detected` → fraud ring alert

**ML Layer — GNN is PRIMARY:**
- **GraphSAGE:** Node-level fraud classification using neighborhood aggregation
- **Community detection:** Louvain algorithm on daily transaction graph snapshot
- **Temporal GNN:** Detect ring formation speed (too-fast community cohesion)
- **Embedding similarity:** Flag accounts whose GNN embeddings fall in known fraud ring clusters

**Classical ML (supporting role):**
- IsolationForest on synchronized activity features
- Spectral clustering to identify suspicious communities

**Response Actions:**
- Freeze all ring accounts simultaneously (prevent coordinated cash-out)
- Forensic investigation: trace SIM purchase location, recharge agents
- Law enforcement referral (DGSN / Gendarmerie Royale) for organized crime cases
- Network intelligence sharing with other operators (Médiateur des Télécommunications)

---

## Appendix A: High-Risk IRSF Destination Countries

| Country | Code | Risk Level | Revenue Share Typical % |
|---|---|---|---|
| Guinea-Conakry | +224 | CRITICAL | 45–65% |
| Cuba | +53 | CRITICAL | 40–60% |
| Latvia | +371 | HIGH | 35–50% |
| Somalia | +252 | HIGH | 40–55% |
| Comoros | +269 | HIGH | 35–50% |
| Papua New Guinea | +675 | MEDIUM | 30–45% |
| Solomon Islands | +677 | MEDIUM | 30–40% |
| Sao Tome | +239 | MEDIUM | 35–50% |

## Appendix B: Fraud Detection Threshold Summary

| Signal | Threshold | Action |
|---|---|---|
| SMS per 5 minutes | > 50 | Block + Alert |
| Unique SMS contacts per hour | > 200 | FLAG |
| International call ratio | > 0.8 | Review |
| IRSF destination + high ratio | Both true | Block |
| Mobile money amount | > 5,000 MAD | Enhanced scrutiny |
| Cashout within 2h of large transfer | Both true | HOLD |
| Behavioral continuity score | < 0.2 | Review |
| Ring clustering coefficient | > 0.5 | GNN analysis |
| SIM dormancy + spike | > 7 days + spike | Alert |

## Appendix C: Data Sources for Detection

| Source | Latency | Coverage |
|---|---|---|
| CDR (voice/SMS/data) | Real-time (< 1s via Kafka) | All events |
| Mobile money transactions | Real-time (< 500ms) | Orange Money, Cash Plus |
| IMEI/device registry | Batch (hourly) | All registered devices |
| Cell tower logs | Real-time | All cell towers |
| Customer profile (CRM) | Batch (daily) | Registered customers |
| Interconnect billing records | Batch (every 4h) | International traffic |
| Fraud blacklists (GSMA) | Batch (daily) | Global fraud intelligence |

---

*Document maintained by: Fraud Intelligence Team*
*Next review date: 2026-06-16*
