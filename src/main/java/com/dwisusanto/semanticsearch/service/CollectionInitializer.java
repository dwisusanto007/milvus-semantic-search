package com.dwisusanto.semanticsearch.service;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.springframework.boot.context.event.ApplicationReadyEvent;
import org.springframework.context.event.EventListener;
import org.springframework.stereotype.Component;

import com.dwisusanto.semanticsearch.config.MilvusProperties;
import com.dwisusanto.semanticsearch.embedding.EmbeddingClient;
import com.dwisusanto.semanticsearch.exception.VectorStoreException;

import io.milvus.v2.client.MilvusClientV2;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.collection.request.LoadCollectionReq;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;

/**
 * Creates the collection and its index on first start, then loads it into memory.
 *
 * <p>Milvus will not serve a search until the collection is loaded, and building the
 * index after data is already present is far slower than creating it up front. Doing
 * both here keeps a fresh environment one command away from working, which is what
 * makes this runnable on a laptop and in CI without a manual setup step.
 */
@Slf4j
@Component
@RequiredArgsConstructor
public class CollectionInitializer {

    public static final String FIELD_PK = "id";
    public static final String FIELD_DOCUMENT_ID = "document_id";
    public static final String FIELD_TITLE = "title";
    public static final String FIELD_CATEGORY = "category";
    public static final String FIELD_CONTENT = "content";
    public static final String FIELD_EMBEDDING = "embedding";

    private final MilvusClientV2 client;
    private final MilvusProperties properties;
    private final EmbeddingClient embeddingClient;

    @EventListener(ApplicationReadyEvent.class)
    public void initialise() {
        MilvusProperties.Collection config = properties.getCollection();

        // A mismatch here is the single most common cause of confusing insert
        // failures, so fail loudly at startup rather than at the first request.
        if (embeddingClient.dimension() != config.getDimension()) {
            throw new IllegalStateException("Embedding dimension " + embeddingClient.dimension()
                    + " does not match configured collection dimension " + config.getDimension());
        }

        try {
            boolean exists = client.hasCollection(
                    HasCollectionReq.builder().collectionName(config.getName()).build());

            if (exists) {
                log.info("Collection {} already exists", config.getName());
            } else {
                createCollection(config);
                log.info("Created collection {} with {} index on {} metric",
                        config.getName(), config.getIndexType(), config.getMetricType());
            }

            client.loadCollection(
                    LoadCollectionReq.builder().collectionName(config.getName()).build());
            log.info("Collection {} loaded and ready", config.getName());

        } catch (Exception ex) {
            throw new VectorStoreException(
                    "Could not initialise Milvus collection " + config.getName() + ": " + ex.getMessage(), ex);
        }
    }

    private void createCollection(MilvusProperties.Collection config) {
        CreateCollectionReq.CollectionSchema schema = client.createSchema();

        schema.addField(AddFieldReq.builder()
                .fieldName(FIELD_PK)
                .dataType(DataType.Int64)
                .isPrimaryKey(true)
                .autoID(true)
                .build());

        schema.addField(AddFieldReq.builder()
                .fieldName(FIELD_DOCUMENT_ID)
                .dataType(DataType.VarChar)
                .maxLength(64)
                .build());

        schema.addField(AddFieldReq.builder()
                .fieldName(FIELD_TITLE)
                .dataType(DataType.VarChar)
                .maxLength(512)
                .build());

        schema.addField(AddFieldReq.builder()
                .fieldName(FIELD_CATEGORY)
                .dataType(DataType.VarChar)
                .maxLength(64)
                .build());

        schema.addField(AddFieldReq.builder()
                .fieldName(FIELD_CONTENT)
                .dataType(DataType.VarChar)
                .maxLength(config.getMaxContentLength())
                .build());

        schema.addField(AddFieldReq.builder()
                .fieldName(FIELD_EMBEDDING)
                .dataType(DataType.FloatVector)
                .dimension(config.getDimension())
                .build());

        Map<String, Object> indexExtra = new HashMap<>();
        indexExtra.put("M", config.getHnswM());
        indexExtra.put("efConstruction", config.getHnswEfConstruction());

        IndexParam indexParam = IndexParam.builder()
                .fieldName(FIELD_EMBEDDING)
                .indexType(IndexParam.IndexType.valueOf(config.getIndexType()))
                .metricType(IndexParam.MetricType.valueOf(config.getMetricType()))
                .extraParams(indexExtra)
                .build();

        client.createCollection(CreateCollectionReq.builder()
                .collectionName(config.getName())
                .collectionSchema(schema)
                .indexParams(List.of(indexParam))
                .build());
    }
}
