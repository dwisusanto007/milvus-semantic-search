package com.dwisusanto.semanticsearch.service;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import org.springframework.stereotype.Service;

import com.dwisusanto.semanticsearch.config.MilvusProperties;
import com.dwisusanto.semanticsearch.embedding.EmbeddingClient;
import com.dwisusanto.semanticsearch.exception.VectorStoreException;
import com.dwisusanto.semanticsearch.web.dto.IngestRequest;
import com.dwisusanto.semanticsearch.web.dto.IngestResponse;
import com.dwisusanto.semanticsearch.web.dto.SearchHit;
import com.dwisusanto.semanticsearch.web.dto.SearchRequest;
import com.dwisusanto.semanticsearch.web.dto.SearchResponse;
import com.google.gson.Gson;
import com.google.gson.JsonObject;

import io.milvus.v2.client.MilvusClientV2;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.BaseVector;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.DeleteResp;
import io.milvus.v2.service.vector.response.InsertResp;
import io.milvus.v2.service.vector.response.SearchResp;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;

/**
 * Ingest and search against the Milvus collection.
 *
 * <p>Re-ingesting an existing {@code documentId} deletes the previous row first.
 * Milvus has no upsert semantics on a non-primary field, so without that step a
 * document edited three times would come back three times in search results, each
 * with different content. Getting this wrong is the most common bug in a first
 * vector search service.
 */
@Slf4j
@Service
@RequiredArgsConstructor
public class DocumentService {

    private final MilvusClientV2 client;
    private final EmbeddingClient embeddingClient;
    private final MilvusProperties properties;
    private final Gson gson = new Gson();

    public IngestResponse ingest(IngestRequest request) {
        String collection = properties.getCollection().getName();

        // Delete first so a re-ingest replaces rather than duplicates.
        deleteByDocumentId(request.documentId());

        float[] vector = embeddingClient.embed(request.content());

        JsonObject row = new JsonObject();
        row.addProperty(CollectionInitializer.FIELD_DOCUMENT_ID, request.documentId());
        row.addProperty(CollectionInitializer.FIELD_TITLE, request.title());
        row.addProperty(CollectionInitializer.FIELD_CATEGORY, request.category());
        row.addProperty(CollectionInitializer.FIELD_CONTENT, request.content());
        row.add(CollectionInitializer.FIELD_EMBEDDING, gson.toJsonTree(vector));

        try {
            InsertResp response = client.insert(InsertReq.builder()
                    .collectionName(collection)
                    .data(List.of(row))
                    .build());

            log.debug("Ingested document {} ({} row)", request.documentId(), response.getInsertCnt());
            return new IngestResponse(request.documentId(), response.getInsertCnt());

        } catch (Exception ex) {
            throw new VectorStoreException("Insert failed for document " + request.documentId(), ex);
        }
    }

    public SearchResponse search(SearchRequest request) {
        String collection = properties.getCollection().getName();
        long startedAt = System.nanoTime();

        float[] queryVector = embeddingClient.embed(request.query());
        List<BaseVector> queryVectors = List.of(new FloatVec(queryVector));

        SearchReq.SearchReqBuilder<?, ?> builder = SearchReq.builder()
                .collectionName(collection)
                .data(queryVectors)
                .topK(request.topKOrDefault())
                .outputFields(List.of(
                        CollectionInitializer.FIELD_DOCUMENT_ID,
                        CollectionInitializer.FIELD_TITLE,
                        CollectionInitializer.FIELD_CATEGORY,
                        CollectionInitializer.FIELD_CONTENT));

        // Pre-filtering: Milvus narrows the candidate set before scoring, which beats
        // fetching topK and discarding non-matching rows afterwards.
        if (request.category() != null && !request.category().isBlank()) {
            builder.filter(CollectionInitializer.FIELD_CATEGORY + " == \"" + escape(request.category()) + "\"");
        }

        try {
            SearchResp response = client.search(builder.build());

            List<SearchHit> hits = new ArrayList<>();
            List<List<SearchResp.SearchResult>> results = response.getSearchResults();

            // One inner list per query vector. We send a single vector, so take the first.
            if (results != null && !results.isEmpty()) {
                for (SearchResp.SearchResult result : results.get(0)) {
                    hits.add(toHit(result));
                }
            }

            long tookMs = (System.nanoTime() - startedAt) / 1_000_000;
            return new SearchResponse(request.query(), hits.size(), tookMs, hits);

        } catch (Exception ex) {
            throw new VectorStoreException("Search failed: " + ex.getMessage(), ex);
        }
    }

    public long deleteByDocumentId(String documentId) {
        String collection = properties.getCollection().getName();
        try {
            DeleteResp response = client.delete(DeleteReq.builder()
                    .collectionName(collection)
                    .filter(CollectionInitializer.FIELD_DOCUMENT_ID + " == \"" + escape(documentId) + "\"")
                    .build());
            return response.getDeleteCnt();
        } catch (Exception ex) {
            throw new VectorStoreException("Delete failed for document " + documentId, ex);
        }
    }

    private SearchHit toHit(SearchResp.SearchResult result) {
        Map<String, Object> entity = result.getEntity();
        return new SearchHit(
                stringField(entity, CollectionInitializer.FIELD_DOCUMENT_ID),
                stringField(entity, CollectionInitializer.FIELD_TITLE),
                stringField(entity, CollectionInitializer.FIELD_CATEGORY),
                stringField(entity, CollectionInitializer.FIELD_CONTENT),
                result.getScore() == null ? 0f : result.getScore());
    }

    private static String stringField(Map<String, Object> entity, String name) {
        if (entity == null) {
            return null;
        }
        Object value = entity.get(name);
        return value == null ? null : value.toString();
    }

    /**
     * Milvus filter expressions are strings, so a quote in user input would break the
     * expression. Escaping is not optional here even though the values are internal.
     */
    private static String escape(String value) {
        return value.replace("\\", "\\\\").replace("\"", "\\\"");
    }
}
