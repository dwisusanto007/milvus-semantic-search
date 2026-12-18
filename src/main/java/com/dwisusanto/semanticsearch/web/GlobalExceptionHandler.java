package com.dwisusanto.semanticsearch.web;

import java.time.Instant;
import java.util.stream.Collectors;

import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.MethodArgumentNotValidException;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RestControllerAdvice;

import com.dwisusanto.semanticsearch.exception.EmbeddingException;
import com.dwisusanto.semanticsearch.exception.VectorStoreException;
import com.dwisusanto.semanticsearch.web.dto.ApiError;

import lombok.extern.slf4j.Slf4j;

/**
 * Turns internal failures into responses a caller can act on.
 *
 * <p>Embedding and vector store problems are mapped to 503 rather than 500 on
 * purpose: they are nearly always a dependency being down or slow, which is
 * retryable, and clients behave better when told so.
 */
@Slf4j
@RestControllerAdvice
public class GlobalExceptionHandler {

    @ExceptionHandler(MethodArgumentNotValidException.class)
    public ResponseEntity<ApiError> onValidationError(MethodArgumentNotValidException ex) {
        String details = ex.getBindingResult().getFieldErrors().stream()
                .map(error -> error.getField() + " " + error.getDefaultMessage())
                .collect(Collectors.joining("; "));

        return build(HttpStatus.BAD_REQUEST, "Validation failed", details);
    }

    @ExceptionHandler(EmbeddingException.class)
    public ResponseEntity<ApiError> onEmbeddingError(EmbeddingException ex) {
        log.error("Embedding failure", ex);
        return build(HttpStatus.SERVICE_UNAVAILABLE, "Embedding unavailable", ex.getMessage());
    }

    @ExceptionHandler(VectorStoreException.class)
    public ResponseEntity<ApiError> onVectorStoreError(VectorStoreException ex) {
        log.error("Vector store failure", ex);
        return build(HttpStatus.SERVICE_UNAVAILABLE, "Vector store unavailable", ex.getMessage());
    }

    @ExceptionHandler(Exception.class)
    public ResponseEntity<ApiError> onUnexpectedError(Exception ex) {
        log.error("Unexpected failure", ex);
        // Deliberately vague to the caller. Details stay in the log.
        return build(HttpStatus.INTERNAL_SERVER_ERROR, "Internal error", "Unexpected error");
    }

    private ResponseEntity<ApiError> build(HttpStatus status, String error, String message) {
        return ResponseEntity.status(status)
                .body(new ApiError(Instant.now(), status.value(), error, message));
    }
}
