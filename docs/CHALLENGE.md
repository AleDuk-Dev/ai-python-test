# AI Engineer Challenge: Intelligent Notification Service

> English translation of the original challenge statement, which was written in Spanish.

## The Challenge
Your goal is to implement a service that processes natural-language input, extracts structured information using an AI engine and coordinates the delivery of notifications. The solution must be able to handle LLM uncertainty (noisy responses, inconsistent formats) and the latency of cognitive processing.

```mermaid
flowchart LR
    A[User Input] --> B(Your App)
    B <--> C[AI API]
    B --> D[Notification Provider]
    
    style B fill:#1a2a6c,stroke:#fff,stroke-width:2px,color:#fff
```

---

## API Contract
So that the validation suite can run its tests, you must implement exactly the following endpoints on a **FastAPI** instance running on port `5000`.

### Structure requirements
- **Entry point:** `app/main.py`
- **Instance:** `app = FastAPI()`
- **Local port:** `localhost:5000`

### 1. Intent ingestion
- **POST** `/v1/requests`
- **Input:** `{"user_input": "Manda un mail a feda@test.com diciendo hola"}` ("Send an email to feda@test.com saying hello")
- **Output:** `201 Created` with `{"id": "string"}`

### 2. Delivery processing
- **POST** `/v1/requests/{id}/process`
- **Expected logic:**
    1. **Extraction:** Call the AI at `localhost:3001/v1/ai/extract`.
    2. **Prompting:** Design a `system prompt` that extracts: `{"to": "...", "message": "...", "type": "email|sms"}`.
    3. **Guardrails:** Implement logic to clean and validate the response (strip Markdown, fix malformed JSON, etc).
    4. **Notification:** If valid, send it to `localhost:3001/v1/notify`.
- **Output:** `200 OK` or `202 Accepted`

> **Note on the prompt:** To keep the tests stable, the mock uses internal logic to resolve the extraction. However, the quality and robustness of your instructions (prompting) will be decisive factors in the human evaluation.

### 3. Status query
- **GET** `/v1/requests/{id}`
- **Output:** `200 OK` with `{"id": "string", "status": "queued|processing|sent|failed"}`

---

## Provider integration
The AI engine and the notification service are available at `localhost:3001`. Both require the security header: `X-API-Key: test-dev-2026`.

- **AI engine:** `/v1/ai/extract` (standard `system`/`user` message schema).
- **Notifications:** `/v1/notify` (schema defined in the provider docs).
- **Documentation:** The Swagger docs are at `http://localhost:3001/docs`.

---

## Running and evaluation
1. **Start the infrastructure:** `docker-compose up -d provider influxdb grafana`
2. **Your application:** `docker-compose up -d --build app`
3. **Validation (k6):** `docker-compose run --rm load-test`
4. **Results:** View the scorecard in real time in [Grafana (localhost:3000)](http://localhost:3000/d/ia-performance-scorecard/)

---
*Robustness against unexpected errors, prompting quality and processing pipeline architecture will be assessed.*
