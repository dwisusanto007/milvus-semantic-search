package com.dwisusanto.semanticsearch.embedding;

import java.util.Comparator;
import java.util.List;
import java.util.Map;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

import com.dwisusanto.semanticsearch.config.MilvusProperties;
import com.dwisusanto.semanticsearch.exception.EmbeddingException;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;

import lombok.extern.slf4j.Slf4j;

/**
 * Calls an OpenAI-compatible {@code /v1/embeddings} endpoint.
 *
 * <p>Compatible with OpenAI, Azure OpenAI, and self-hosted servers implementing the
 * same contract such as vLLM, Ollama, or Text Embeddings Inference. For a bank the
 * self-hosted route is usually the only one legal signs off on, because document
 * text never leaves the network.
 *
 * <p>Activated with {@code embedding.provider=remote}.
 */
@Slf4j
@Component
@ConditionalOnProperty(name = "embedding.provider", havingValue = "remote")
public class RemoteEmbeddingClient implements EmbeddingClient {

    private final RestClient restClient;
    private final String model;
    private final int dimension;

    public RemoteEmbeddingClient(
            MilvusProperties milvusProperties,
            @Value("${embedding.remote.base-url}") String baseUrl,
            @Value("${embedding.remote.api-key:}") String apiKey,
            @Value("${embedding.remote.model}") String model) {

        this.model = model;
        this.dimension = milvusProperties.getCollection().getDimension();

        RestClient.Builder builder = RestClient.builder()
                .baseUrl(baseUrl)
                .defaultHeader(HttpHeaders.CONTENT_TYPE, MediaType.APPLICATION_JSON_VALUE);

        if (!apiKey.isBlank()) {
            builder.defaultHeader(HttpHeaders.AUTHORIZATION, "Bearer " + apiKey);
        }

        this.restClient = builder.build();
        log.info("Remote embeddings enabled. model={} dimension={}", model, dimension);
    }

    @Override
    public int dimension() {
        return dimension;
    }

    @Override
    public float[] embed(String text) {
        return embedAll(List.of(text)).get(0);
    }

    @Override
    public List<float[]> embedAll(List<String> texts) {
        if (texts.isEmpty()) {
            return List.of();
        }
        EmbeddingResponse response;
        try {
            response = restClient.post()
                    .uri("/v1/embeddings")
                    .body(Map.of("model", model, "input", texts))
                    .retrieve()
                    .body(EmbeddingResponse.class);
        } catch (Exception ex) {
            throw new EmbeddingException("Embedding request failed: " + ex.getMessage(), ex);
        }

        if (response == null || response.data() == null || response.data().size() != texts.size()) {
            int returned = (response == null || response.data() == null) ? 0 : response.data().size();
            throw new EmbeddingException(
                    "Embedding endpoint returned " + returned + " vectors for " + texts.size() + " inputs");
        }

        // The spec does not promise ordering, so sort by index before mapping back.
        return response.data().stream()
                .sorted(Comparator.comparingInt(EmbeddingItem::index))
                .map(item -> toFloatArray(item.embedding()))
                .toList();
    }

    private float[] toFloatArray(List<Double> values) {
        if (values == null || values.size() != dimension) {
            // Caught here so the error names the real problem, instead of surfacing
            // later as an opaque Milvus schema rejection.
            throw new EmbeddingException("Model returned dimension "
                    + (values == null ? 0 : values.size())
                    + " but the collection expects " + dimension);
        }
        float[] vector = new float[values.size()];
        for (int i = 0; i < values.size(); i++) {
            vector[i] = values.get(i).floatValue();
        }
        return vector;
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    record EmbeddingResponse(List<EmbeddingItem> data) {
    }

    @JsonIgnoreProperties(ignoreUnknown = true)
    record EmbeddingItem(int index, List<Double> embedding) {
    }
}
