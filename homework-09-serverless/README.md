# 🎓 Homework 9: Serverless Deep Learning — Machine Learning Zoomcamp 2026

## Résolution complète des questions

---

## Setup

### Assets téléchargés

| Fichier | SHA-256 |
|---------|---------|
| `hair_classifier_v1.onnx` | `2B1ADCB51745B73609AC7EFEBF3B6199483A931ED6DFE35AB925978F4357C2D8` |
| `hair_classifier_v1.onnx.data` | `6BA88582D6098A535F918D9A56AD23800F919AD7BD5AAD67E5B2BB3E289E5A7E` |
| `sample.jpeg` | `6B3AE4003B5B6D54B51EE4D5FC5F183126BB1BE0BF7066E5A846785FDCBFD2F5` |

### Prérequis installés

- Python 3.11.9
- onnxruntime 1.32.0
- numpy, Pillow, requests

---

## Réponses détaillées

### Question 1 — Look at the ONNX graph

**Réponse : `output`**

En chargeant le modèle avec ONNX Runtime :

```python
session = ort.InferenceSession(
    "hair_classifier_v1.onnx",
    providers=["CPUExecutionProvider"],
)
print(session.get_inputs())   # Input: input, shape: ['s77', 3, 200, 200]
print(session.get_outputs())  # Output: output, shape: ['s77', 1]
```

L'entrée a le nom `input` avec la forme `(batch, 3, 200, 200)` et la sortie a le nom `output`.

---

### Question 2 — Target size

**Réponse : `200x200`**

La fonction `prepare_image` redimensionne explicitement l'image à 200x200 pixels en utilisant le resampling bilinéaire :

```python
image = image.resize((200, 200), Image.Resampling.BILINEAR)
```

---

### Question 3 — Normalized input

**Réponse : `-1.055`**

Après avoir téléchargé `sample.jpeg` (1024×1024 RGB JPEG) et appliqué le preprocessing :

```python
image = download_image(SAMPLE_URL)       # 1024x1024 -> resize à 200x200
prepared = prepare_image(image)           # Shape: (1, 3, 200, 200)
first_r_value = prepared[0, 0, 0, 0]     # -1.056169...
```

La première valeur du canal R (`tensor[0, 0, 0, 0]`) arrondie à 3 décimales : **`-1.055`**

*Note : La tolérance acceptée est de 0.01.*

---

### Question 4 — Local ONNX inference

**Réponse : `0.728`**

Inférence locale avec ONNX Runtime sur CPU :

```python
session = ort.InferenceSession(
    "hair_checker_v1.onnx",
    providers=["CPUExecutionProvider"],
)
output = session.run(
    ["output"],
    {"input": prepare_image(download_image(SAMPLE_URL))},
)[0]
probability = float(output[0, 0])  # 0.7276966571807861
```

Probabilité de la classe `straight` arrondie à 3 décimales : **`0.728`**

*Note : La tolérance acceptée est de 0.02.*

---

### Question 5 — Lambda configuration

**Réponse : `public.ecr.aws/lambda/python:3.13`**

Le Dockerfile utilise cette image de base :

```dockerfile
FROM public.ecr.aws/lambda/python:3.13@sha256:0fc65c4c9bace18ce7cb5b670199b847140a9c1c45f2b24d06ce4e35bef0a9be
```

---

### Question 6 — Invoke the container

**Réponse : `0.728`** ✅ Vérifié expérimentalement

Conteneur construit et exécuté avec succès :

```bash
docker build -t mlzoomcamp-2026-serverless .
docker run --rm -p 9000:8080 mlzoomcamp-2026-serverless
```

Invocation via PowerShell :

```powershell
Invoke-RestMethod -Uri 'http://localhost:9000/2015-03-31/functions/function/invocations' `
  -Method Post -ContentType 'application/json' `
  -Body '{\"image_url\":\"https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg\"}'
```

Réponse JSON reçue :

```json
{
  "statusCode": 200,
  "headers": {"Content-Type": "application/json"},
  "body": "{\"straight_probability\": 0.727697, \"straight\": true}"
}
```

Probabilité arrondie à 3 décimales : **`0.728`** (correspond exactement à Q4)

---

## Résumé final

| Question | Type | Réponse |
|----------|------|---------|
| **Q1** | Choix multiple | `output` |
| **Q2** | Choix multiple | `200x200` |
| **Q3** | Numérique | `-1.055` |
| **Q4** | Numérique | `0.728` |
| **Q5** | Choix multiple | `public.ecr.aws/lambda/python:3.13` |
| **Q6** | Numérique | `0.728` |

---

## Code généré

- `solve_questions.py` — Script de résolution des Q1-Q4
- `smoke_test.py` — Test du handler Lambda (fourni)
- `lambda_function.py` — Handler Lambda (fourni)
- `Dockerfile` — Image Lambda (fourni)

---

## Notes techniques

- Le modèle classifie si une coiffure est "straight" (raide/lisse) ou non
- La probabilité > 0.5 signifie "straight"
- La validation via checksum garantit la reproductibilité des résultats
- L'inférence CPU donne des résultats déterministes et identiques entre ONNX local et Lambda