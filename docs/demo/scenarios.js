window.DEMO = {
 "threshold": 0.3653,
 "scenarios": [
  {
   "id": "normal",
   "name": "Client ordinaire",
   "story": "Quelques appels et SMS à des proches, au fil de la journée.",
   "fraud": false,
   "events": [
    {
     "minute": 2,
     "type": "voice",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0012,
     "anomaly": 0.0837,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 87,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.001,
     "anomaly": 0.0155,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 143,
     "type": "voice",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0009,
     "anomaly": 0.0036,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 228,
     "type": "voice",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0012,
     "anomaly": 0.0004,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 296,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0007,
     "anomaly": 0.0218,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 356,
     "type": "voice",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0006,
     "anomaly": 0.0122,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 422,
     "type": "voice",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0007,
     "anomaly": 0.1169,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 503,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0005,
     "anomaly": 0.1227,
     "decision": "NORMAL",
     "rules": []
    }
   ]
  },
  {
   "id": "traveller",
   "name": "Voyageur",
   "story": "Un client appelle de Casablanca, prend l'avion, puis appelle de Paris.",
   "fraud": false,
   "events": [
    {
     "minute": 0,
     "type": "voice",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0012,
     "anomaly": 0.0717,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 50,
     "type": "voice",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0013,
     "anomaly": 0.0,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 410,
     "type": "voice",
     "country": "MA",
     "place": "Paris",
     "score": 0.2095,
     "anomaly": 0.3308,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 520,
     "type": "voice",
     "country": "MA",
     "place": "Paris",
     "score": 0.0476,
     "anomaly": 0.3904,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 640,
     "type": "voice",
     "country": "MA",
     "place": "Paris",
     "score": 0.0391,
     "anomaly": 0.3805,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 760,
     "type": "voice",
     "country": "MA",
     "place": "Paris",
     "score": 0.0412,
     "anomaly": 0.3705,
     "decision": "NORMAL",
     "rules": []
    }
   ]
  },
  {
   "id": "irsf",
   "name": "Numéros surtaxés",
   "story": "Une ligne piratée appelle sans arrêt un numéro surtaxé à l'étranger.",
   "fraud": true,
   "events": [
    {
     "minute": 0,
     "type": "voice",
     "country": "GN",
     "place": "Casablanca",
     "score": 0.1559,
     "anomaly": 0.2996,
     "decision": "NORMAL",
     "rules": [
      "IRSF_DESTINATION"
     ]
    },
    {
     "minute": 6,
     "type": "voice",
     "country": "GN",
     "place": "Casablanca",
     "score": 0.839,
     "anomaly": 0.4557,
     "decision": "FRAUD",
     "rules": [
      "IRSF_DESTINATION"
     ]
    },
    {
     "minute": 12,
     "type": "voice",
     "country": "GN",
     "place": "Casablanca",
     "score": 0.9498,
     "anomaly": 0.5865,
     "decision": "FRAUD",
     "rules": [
      "IRSF_DESTINATION"
     ]
    },
    {
     "minute": 18,
     "type": "voice",
     "country": "GN",
     "place": "Casablanca",
     "score": 0.9948,
     "anomaly": 0.6415,
     "decision": "FRAUD",
     "rules": [
      "IRSF_DESTINATION"
     ]
    },
    {
     "minute": 24,
     "type": "voice",
     "country": "GN",
     "place": "Casablanca",
     "score": 0.9974,
     "anomaly": 0.667,
     "decision": "FRAUD",
     "rules": [
      "IRSF_DESTINATION",
      "NIGHT_BURST"
     ]
    },
    {
     "minute": 30,
     "type": "voice",
     "country": "GN",
     "place": "Casablanca",
     "score": 0.9989,
     "anomaly": 0.6812,
     "decision": "FRAUD",
     "rules": [
      "IRSF_DESTINATION",
      "NIGHT_BURST"
     ]
    },
    {
     "minute": 36,
     "type": "voice",
     "country": "GN",
     "place": "Casablanca",
     "score": 0.9993,
     "anomaly": 0.6958,
     "decision": "FRAUD",
     "rules": [
      "IRSF_DESTINATION",
      "NIGHT_BURST"
     ]
    },
    {
     "minute": 42,
     "type": "voice",
     "country": "GN",
     "place": "Casablanca",
     "score": 0.9993,
     "anomaly": 0.7024,
     "decision": "FRAUD",
     "rules": [
      "IRSF_DESTINATION",
      "NIGHT_BURST"
     ]
    },
    {
     "minute": 48,
     "type": "voice",
     "country": "GN",
     "place": "Casablanca",
     "score": 0.9993,
     "anomaly": 0.7074,
     "decision": "FRAUD",
     "rules": [
      "IRSF_DESTINATION",
      "NIGHT_BURST"
     ]
    },
    {
     "minute": 54,
     "type": "voice",
     "country": "GN",
     "place": "Casablanca",
     "score": 0.9993,
     "anomaly": 0.7135,
     "decision": "FRAUD",
     "rules": [
      "IRSF_DESTINATION",
      "NIGHT_BURST"
     ]
    },
    {
     "minute": 60,
     "type": "voice",
     "country": "GN",
     "place": "Casablanca",
     "score": 0.9993,
     "anomaly": 0.7169,
     "decision": "FRAUD",
     "rules": [
      "IRSF_DESTINATION",
      "NIGHT_BURST"
     ]
    },
    {
     "minute": 66,
     "type": "voice",
     "country": "GN",
     "place": "Casablanca",
     "score": 0.9993,
     "anomaly": 0.7189,
     "decision": "FRAUD",
     "rules": [
      "IRSF_DESTINATION",
      "NIGHT_BURST"
     ]
    }
   ]
  },
  {
   "id": "sms",
   "name": "Campagne de SMS",
   "story": "Un numéro envoie un SMS d'hameçonnage à un inconnu toutes les 20 secondes.",
   "fraud": true,
   "events": [
    {
     "minute": 0.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0025,
     "anomaly": 0.1035,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 0.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0147,
     "anomaly": 0.1062,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 0.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.1513,
     "anomaly": 0.1909,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 1.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.2786,
     "anomaly": 0.2337,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 1.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.3321,
     "anomaly": 0.2506,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 1.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.3689,
     "anomaly": 0.2564,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 2.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.3134,
     "anomaly": 0.2616,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 2.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.3732,
     "anomaly": 0.2699,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 2.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.3732,
     "anomaly": 0.2829,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 3.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.3732,
     "anomaly": 0.298,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 3.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.423,
     "anomaly": 0.3121,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 3.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.563,
     "anomaly": 0.325,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 4.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.6225,
     "anomaly": 0.34,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 4.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8338,
     "anomaly": 0.3536,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 4.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8329,
     "anomaly": 0.3675,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 5.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8809,
     "anomaly": 0.3796,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 5.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8542,
     "anomaly": 0.3746,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 5.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.7753,
     "anomaly": 0.3683,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 6.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.7753,
     "anomaly": 0.3627,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 6.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.7753,
     "anomaly": 0.3579,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 6.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.7753,
     "anomaly": 0.3535,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 7.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.7971,
     "anomaly": 0.3504,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 7.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8229,
     "anomaly": 0.3467,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 7.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8229,
     "anomaly": 0.3432,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 8.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8229,
     "anomaly": 0.3408,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 8.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8229,
     "anomaly": 0.3397,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 8.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8229,
     "anomaly": 0.3378,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 9.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8229,
     "anomaly": 0.3371,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 9.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.7916,
     "anomaly": 0.3372,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 9.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.7916,
     "anomaly": 0.3381,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 10.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8016,
     "anomaly": 0.3395,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 10.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8195,
     "anomaly": 0.3405,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 10.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8743,
     "anomaly": 0.3414,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 11.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8875,
     "anomaly": 0.3436,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 11.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8875,
     "anomaly": 0.3447,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 11.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8875,
     "anomaly": 0.3464,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 12.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.8875,
     "anomaly": 0.349,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 12.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.9048,
     "anomaly": 0.351,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 12.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.9048,
     "anomaly": 0.3532,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 13.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.9048,
     "anomaly": 0.3564,
     "decision": "FRAUD",
     "rules": [
      "MASS_SMS"
     ]
    }
   ]
  },
  {
   "id": "swap",
   "name": "SIM swap",
   "story": "Le numéro d'un client de Casablanca apparaît à Paris 40 minutes plus tard.",
   "fraud": true,
   "events": [
    {
     "minute": 0,
     "type": "voice",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.003,
     "anomaly": 0.0679,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 40,
     "type": "sms",
     "country": "MA",
     "place": "Paris",
     "score": 0.8748,
     "anomaly": 0.4387,
     "decision": "FRAUD",
     "rules": [
      "IMPOSSIBLE_TRAVEL"
     ]
    },
    {
     "minute": 47,
     "type": "sms",
     "country": "MA",
     "place": "Paris",
     "score": 0.9331,
     "anomaly": 0.5098,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 54,
     "type": "sms",
     "country": "MA",
     "place": "Paris",
     "score": 0.9695,
     "anomaly": 0.5708,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 61,
     "type": "sms",
     "country": "MA",
     "place": "Paris",
     "score": 0.9751,
     "anomaly": 0.5987,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 68,
     "type": "sms",
     "country": "MA",
     "place": "Paris",
     "score": 0.9828,
     "anomaly": 0.6391,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 75,
     "type": "sms",
     "country": "MA",
     "place": "Paris",
     "score": 0.9737,
     "anomaly": 0.6651,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 82,
     "type": "sms",
     "country": "MA",
     "place": "Paris",
     "score": 0.9716,
     "anomaly": 0.6793,
     "decision": "FRAUD",
     "rules": []
    }
   ]
  },
  {
   "id": "company",
   "name": "Entreprise pressée",
   "story": "Une entreprise prévient ses clients par SMS, un toutes les 40 secondes.",
   "fraud": false,
   "events": [
    {
     "minute": 0.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0025,
     "anomaly": 0.1035,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 0.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0147,
     "anomaly": 0.1062,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 1.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.1513,
     "anomaly": 0.1909,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 2.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.2786,
     "anomaly": 0.2337,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 2.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.3321,
     "anomaly": 0.2506,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 3.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.3689,
     "anomaly": 0.2564,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 4.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.3134,
     "anomaly": 0.2616,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 4.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.3732,
     "anomaly": 0.2699,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 5.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.3732,
     "anomaly": 0.2625,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 6.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.3732,
     "anomaly": 0.2565,
     "decision": "FRAUD",
     "rules": []
    },
    {
     "minute": 6.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.2047,
     "anomaly": 0.2492,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 7.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.1266,
     "anomaly": 0.2424,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 8.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.111,
     "anomaly": 0.2366,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 8.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0975,
     "anomaly": 0.2305,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 9.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0896,
     "anomaly": 0.2233,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 10.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0771,
     "anomaly": 0.2143,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 10.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0744,
     "anomaly": 0.2049,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 11.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0744,
     "anomaly": 0.1949,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 12.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0744,
     "anomaly": 0.1942,
     "decision": "NORMAL",
     "rules": []
    },
    {
     "minute": 12.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0744,
     "anomaly": 0.1943,
     "decision": "NORMAL",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 13.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0776,
     "anomaly": 0.194,
     "decision": "NORMAL",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 14.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.0874,
     "anomaly": 0.1953,
     "decision": "NORMAL",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 14.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.136,
     "anomaly": 0.1954,
     "decision": "NORMAL",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 15.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.136,
     "anomaly": 0.1953,
     "decision": "NORMAL",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 16.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.136,
     "anomaly": 0.196,
     "decision": "NORMAL",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 16.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.136,
     "anomaly": 0.1976,
     "decision": "NORMAL",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 17.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.136,
     "anomaly": 0.1978,
     "decision": "NORMAL",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 18.0,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.136,
     "anomaly": 0.1987,
     "decision": "NORMAL",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 18.67,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.1369,
     "anomaly": 0.1998,
     "decision": "NORMAL",
     "rules": [
      "MASS_SMS"
     ]
    },
    {
     "minute": 19.33,
     "type": "sms",
     "country": "MA",
     "place": "Casablanca",
     "score": 0.1527,
     "anomaly": 0.2013,
     "decision": "NORMAL",
     "rules": [
      "MASS_SMS"
     ]
    }
   ]
  }
 ]
};
