package com.dwisusanto.semanticsearch.web.dto;

public record SearchHit(
        String documentId,
        String title,
        String category,
        String content,
        float score) {
}
