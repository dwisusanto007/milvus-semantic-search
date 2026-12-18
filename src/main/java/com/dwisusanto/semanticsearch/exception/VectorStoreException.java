package com.dwisusanto.semanticsearch.exception;

/** Raised when Milvus rejects an operation or cannot be reached. */
public class VectorStoreException extends RuntimeException {

    public VectorStoreException(String message) {
        super(message);
    }

    public VectorStoreException(String message, Throwable cause) {
        super(message, cause);
    }
}
