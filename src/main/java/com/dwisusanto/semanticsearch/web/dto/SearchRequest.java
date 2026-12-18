package com.dwisusanto.semanticsearch.web.dto;

import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;

/**
 * @param query    natural language query
 * @param topK     how many hits to return
 * @param category optional filter. When set, Milvus narrows the search with a
 *                 boolean expression before scoring, which is both faster and more
 *                 accurate than filtering the results afterwards.
 */
public record SearchRequest(
        @NotBlank @Size(max = 2048) String query,
        @Min(1) @Max(100) Integer topK,
        @Size(max = 64) String category) {

    public int topKOrDefault() {
        return topK == null ? 5 : topK;
    }
}
