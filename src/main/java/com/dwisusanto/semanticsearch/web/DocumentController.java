package com.dwisusanto.semanticsearch.web;

import java.util.Map;

import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import com.dwisusanto.semanticsearch.service.DocumentService;
import com.dwisusanto.semanticsearch.web.dto.IngestRequest;
import com.dwisusanto.semanticsearch.web.dto.IngestResponse;
import com.dwisusanto.semanticsearch.web.dto.SearchRequest;
import com.dwisusanto.semanticsearch.web.dto.SearchResponse;

import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.tags.Tag;
import jakarta.validation.Valid;
import lombok.RequiredArgsConstructor;

@RestController
@RequestMapping("/api/v1/documents")
@RequiredArgsConstructor
@Tag(name = "Documents", description = "Index and semantically search internal documents")
public class DocumentController {

    private final DocumentService documentService;

    @PostMapping
    @Operation(summary = "Index a document. Re-sending the same documentId replaces it.")
    public ResponseEntity<IngestResponse> ingest(@Valid @RequestBody IngestRequest request) {
        return ResponseEntity.status(HttpStatus.CREATED).body(documentService.ingest(request));
    }

    @PostMapping("/search")
    @Operation(summary = "Semantic search, optionally narrowed to one category")
    public SearchResponse search(@Valid @RequestBody SearchRequest request) {
        return documentService.search(request);
    }

    @DeleteMapping("/{documentId}")
    @Operation(summary = "Remove a document from the index")
    public Map<String, Object> delete(@PathVariable String documentId) {
        long deleted = documentService.deleteByDocumentId(documentId);
        return Map.of("documentId", documentId, "deleted", deleted);
    }
}
