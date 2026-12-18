package com.dwisusanto.semanticsearch.exception;

/** Raised when the embedding model cannot be reached or returns something unusable. */
public class EmbeddingException extends RuntimeException {

    public EmbeddingException(String message) {
        super(message);
    }

    public EmbeddingException(String message, Throwable cause) {
        super(message, cause);
    }
}
