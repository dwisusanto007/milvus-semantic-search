package com.dwisusanto.semanticsearch.web.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;

/**
 * One document to index.
 *
 * @param documentId business identifier, so the caller can re-ingest or delete later
 * @param title      short human readable label returned with search hits
 * @param content    the text that gets embedded
 * @param category   coarse grouping used for filtered search, e.g. "credit-policy"
 */
public record IngestRequest(
        @NotBlank @Size(max = 64) String documentId,
        @NotBlank @Size(max = 512) String title,
        @NotBlank @Size(max = 8192) String content,
        @NotBlank @Size(max = 64) String category) {
}
