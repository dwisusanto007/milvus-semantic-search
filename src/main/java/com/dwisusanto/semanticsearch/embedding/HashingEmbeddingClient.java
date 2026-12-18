package com.dwisusanto.semanticsearch.embedding;

import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.zip.CRC32;

import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

import com.dwisusanto.semanticsearch.config.MilvusProperties;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;

/**
 * Deterministic embeddings produced by the hashing trick, with no model and no
 * network call.
 *
 * <p>This exists so the project runs and its tests pass on a laptop with nothing but
 * Docker, and so CI does not depend on an API key. It uses real feature hashing over
 * word unigrams and bigrams, then L2 normalises, so vectors behave sensibly under
 * cosine similarity: documents sharing wording score higher than documents that do
 * not.
 *
 * <p>It is <b>not</b> a semantic model. It matches on surface form, so "car" and
 * "automobile" look unrelated to it. For anything real, switch
 * {@code embedding.provider} to {@code remote} and point it at a sentence embedding
 * model. The rest of the application does not change.
 */
@Slf4j
@Component
@RequiredArgsConstructor
@ConditionalOnProperty(name = "embedding.provider", havingValue = "hashing", matchIfMissing = true)
public class HashingEmbeddingClient implements EmbeddingClient {

    private final MilvusProperties properties;

    @Override
    public int dimension() {
        return properties.getCollection().getDimension();
    }

    @Override
    public float[] embed(String text) {
        int dim = dimension();
        float[] vector = new float[dim];

        if (text == null || text.isBlank()) {
            // A zero vector cannot be normalised and Milvus would reject it under
            // cosine. Return a fixed unit vector so empty input stays well defined.
            vector[0] = 1.0f;
            return vector;
        }

        List<String> tokens = tokenize(text);

        for (String token : tokens) {
            applyFeature(vector, token, dim);
        }
        // Bigrams give the vector a little word-order sensitivity, which matters for
        // phrases like "credit limit" versus "limit credit".
        for (int i = 0; i + 1 < tokens.size(); i++) {
            applyFeature(vector, tokens.get(i) + "_" + tokens.get(i + 1), dim);
        }

        return l2Normalise(vector);
    }

    private static void applyFeature(float[] vector, String feature, int dim) {
        CRC32 crc = new CRC32();
        crc.update(feature.getBytes(StandardCharsets.UTF_8));
        long hash = crc.getValue();

        int bucket = (int) Math.floorMod(hash, dim);
        // Second hash decides the sign. Signed hashing keeps collisions from
        // systematically inflating buckets.
        int sign = (hash >>> 16 & 1L) == 0 ? 1 : -1;

        vector[bucket] += sign;
    }

    private static float[] l2Normalise(float[] vector) {
        double sumOfSquares = 0.0;
        for (float value : vector) {
            sumOfSquares += (double) value * value;
        }
        if (sumOfSquares == 0.0) {
            vector[0] = 1.0f;
            return vector;
        }
        float norm = (float) Math.sqrt(sumOfSquares);
        for (int i = 0; i < vector.length; i++) {
            vector[i] /= norm;
        }
        return vector;
    }

    private static List<String> tokenize(String text) {
        String[] raw = text.toLowerCase(Locale.ROOT).split("[^\\p{IsAlphabetic}\\p{IsDigit}]+");
        List<String> tokens = new ArrayList<>(raw.length);
        for (String token : raw) {
            if (!token.isBlank()) {
                tokens.add(token);
            }
        }
        return tokens;
    }
}
