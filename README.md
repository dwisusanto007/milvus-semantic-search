# Semantic document search on Milvus

A Spring Boot service that indexes internal bank documents into Milvus and serves
semantic search over a REST API.

Built around the problem a bank actually has: staff cannot find the policy they
need because they search for what they mean, not the words the document happens to
use. Keyword search misses that. Vector search does not.

## Architecture

```
        POST /api/v1/documents                POST /api/v1/documents/search
                  │                                        │
                  ▼                                        ▼
          DocumentService                           DocumentService
                  │                                        │
     ┌────────────┴─────────┐                 ┌────────────┴──────────┐
     ▼                      ▼                 ▼                       ▼
EmbeddingClient       delete by          EmbeddingClient        Milvus search
(text → vector)       document_id        (query → vector)       + category filter
     │                      │                                        │
     └──────────┬───────────┘                                        ▼
                ▼                                              ranked hits
          Milvus insert
```

| Concern | Choice | Why |
| --- | --- | --- |
| Vector store | Milvus 2.5, `MilvusClientV2` | The v1 and v2 client APIs differ a lot. v2 is the current one |
| Index | HNSW, `M=16`, `efConstruction=200` | Good recall/latency balance for a corpus up to a few million rows. IVF_FLAT is cheaper to build but slower to query |
| Metric | COSINE | Matches L2-normalised text embeddings. L2 or IP only if the model is trained for them |
| Primary key | `autoID`, with a separate `document_id` | Business ids stay stable while Milvus manages its own key space |
| Filtering | Pushed into Milvus as an expression | Pre-filtering narrows candidates before scoring. Filtering after `topK` silently drops relevant hits |
| Embeddings | Behind an interface | The model is the part most likely to change once legal reviews where document text is sent |

## Running it

```bash
docker compose up -d          # Milvus standalone, etcd, minio
mvn spring-boot:run
```

Milvus takes about 60 to 90 seconds to become healthy on first start. The
collection and its index are created automatically on application startup.

Index a few documents:

```bash
curl -X POST localhost:8080/api/v1/documents \
  -H 'Content-Type: application/json' \
  -d '{"documentId":"POL-001","title":"Credit limit increase",
       "content":"Requests to raise a card limit above 50 million rupiah require approval from the credit committee.",
       "category":"credit-policy"}'

curl -X POST localhost:8080/api/v1/documents \
  -H 'Content-Type: application/json' \
  -d '{"documentId":"POL-002","title":"Staff parking",
       "content":"Vehicles must be registered with building security before using the staff car park.",
       "category":"facilities"}'
```

Search:

```bash
curl -X POST localhost:8080/api/v1/documents/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"how do I raise a card limit","topK":3}'

# narrowed to one category
curl -X POST localhost:8080/api/v1/documents/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"approval needed","topK":3,"category":"credit-policy"}'
```

Swagger UI is at `http://localhost:8080/swagger-ui.html`.

## Embeddings

Two implementations sit behind `EmbeddingClient`.

**`hashing`** (default) builds vectors with the hashing trick over word unigrams and
bigrams, then L2 normalises. No model, no network, fully deterministic. It exists so
the project runs on any laptop and so `mvn test` needs no API key.

It is not a semantic model. It matches surface form, so "car" and "automobile" look
unrelated to it. That limitation is the point of the interface.

**`remote`** calls any OpenAI-compatible `/v1/embeddings` endpoint:

```bash
EMBEDDING_PROVIDER=remote \
EMBEDDING_BASE_URL=http://localhost:11434 \
EMBEDDING_MODEL=all-minilm \
mvn spring-boot:run
```

Works with Ollama, vLLM, Text Embeddings Inference, Azure OpenAI, or OpenAI. For a
bank the self-hosted options are usually the only ones that pass review, because
document text never leaves the network.

If you switch models, update `milvus.collection.dimension` to match. The application
checks the two agree on startup and refuses to start if they do not, because a
mismatch otherwise shows up much later as an opaque Milvus rejection.

## Tests

```bash
mvn test
```

No Docker needed. Milvus is mocked, so the suite runs in seconds and in CI.

- `HashingEmbeddingClientTest` — dimension, L2 normalisation, determinism, word-order
  sensitivity, and that overlapping wording outscores unrelated wording.
- `DocumentServiceTest` — the contract the service owes callers: delete runs before
  insert so a re-ingest replaces rather than duplicates, the category filter is pushed
  into Milvus rather than applied afterwards, quotes in a filter value are escaped, and
  SDK failures surface as a typed exception rather than leaking.

An end-to-end test against a real Milvus via Testcontainers is the obvious next step.
It is left out on purpose: it needs Docker, adds about a minute per run, and would
make the default build depend on a container image. Worth adding in a pipeline stage
of its own, not in `mvn test`.

## Things worth knowing

- **Re-ingest replaces.** Milvus has no upsert on a non-primary field, so the service
  deletes by `document_id` before inserting. Without that, editing a document three
  times returns it three times with different content. This is the most common bug in
  a first vector search service.
- **Deletes are not immediate.** Milvus marks rows deleted and reclaims them during
  compaction, so a deleted document can still appear briefly in results.
- **Filter values are escaped.** Milvus filters are strings, so a quote in user input
  would otherwise break the expression.
- **Dependency failures return 503, not 500.** Embedding and Milvus problems are nearly
  always a dependency being down, which is retryable, and clients behave better when
  told so.
- **No chunking yet.** Long documents are embedded whole, which dilutes the vector.
  Production would split into passages of a few hundred tokens with overlap and store
  one row per chunk. That is the first thing to add.

## Stack

Java 17, Spring Boot 3.3, Milvus Java SDK 2.5 (`MilvusClientV2`), Docker Compose,
springdoc OpenAPI, JUnit 5, Mockito, AssertJ, Lombok.
