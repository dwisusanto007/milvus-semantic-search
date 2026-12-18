package com.dwisusanto.semanticsearch.config;

import org.springframework.boot.context.properties.ConfigurationProperties;

import lombok.Data;

@Data
@ConfigurationProperties(prefix = "milvus")
public class MilvusProperties {

    /** Milvus endpoint, for example http://localhost:19530. */
    private String uri = "http://localhost:19530";

    /** user:password. Milvus standalone ships with root:Milvus. */
    private String token = "root:Milvus";

    /** Connection timeout in milliseconds. */
    private long connectTimeoutMs = 10_000;

    private Collection collection = new Collection();

    @Data
    public static class Collection {

        private String name = "bank_knowledge_base";

        /**
         * Vector width. Must match whatever the embedding model produces. Milvus
         * rejects inserts that disagree with the schema, so this is the single place
         * the two have to stay in step.
         */
        private int dimension = 384;

        /** Maximum characters stored in the content field. */
        private int maxContentLength = 8192;

        /** Created on startup if the collection does not exist yet. */
        private String indexType = "HNSW";

        /**
         * COSINE suits normalised text embeddings. Switch to L2 or IP only if the
         * embedding model is trained for it, otherwise ranking quality drops.
         */
        private String metricType = "COSINE";

        private int hnswM = 16;

        private int hnswEfConstruction = 200;
    }
}
