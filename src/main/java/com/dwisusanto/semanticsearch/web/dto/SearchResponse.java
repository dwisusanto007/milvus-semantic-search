package com.dwisusanto.semanticsearch.web.dto;

import java.util.List;

public record SearchResponse(String query, int returned, long tookMs, List<SearchHit> hits) {
}
