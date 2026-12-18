package com.dwisusanto.semanticsearch.embedding;

import java.util.List;

/**
 * Turns text into a vector.
 *
 * <p>Deliberately an interface. The embedding model is the part of a semantic search
 * system most likely to be swapped: a bank will start on a hosted API, then move to a
 * self-hosted model once legal looks at where document text is being sent. Everything
 * downstream of this interface stays unchanged when that happens.
 */
public interface EmbeddingClient {

    /** Vector width this client produces. Must match the Milvus collection schema. */
    int dimension();

    float[] embed(String text);

    /**
     * Batch variant. Implementations backed by a remote model should override this to
     * send one request instead of many, which is usually an order of magnitude faster
     * and cheaper.
     */
    default List<float[]> embedAll(List<String> texts) {
        return texts.stream().map(this::embed).toList();
    }
}
