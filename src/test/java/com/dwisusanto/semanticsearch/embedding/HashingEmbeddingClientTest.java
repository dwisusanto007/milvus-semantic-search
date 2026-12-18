package com.dwisusanto.semanticsearch.embedding;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.within;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import com.dwisusanto.semanticsearch.config.MilvusProperties;

class HashingEmbeddingClientTest {

    private HashingEmbeddingClient client;

    @BeforeEach
    void setUp() {
        MilvusProperties properties = new MilvusProperties();
        properties.getCollection().setDimension(384);
        client = new HashingEmbeddingClient(properties);
    }

    private static double cosine(float[] a, float[] b) {
        double dot = 0.0;
        for (int i = 0; i < a.length; i++) {
            dot += (double) a[i] * b[i];
        }
        return dot;
    }

    private static double norm(float[] vector) {
        double sum = 0.0;
        for (float value : vector) {
            sum += (double) value * value;
        }
        return Math.sqrt(sum);
    }

    @Test
    @DisplayName("vectors match the configured dimension")
    void producesConfiguredDimension() {
        assertThat(client.embed("credit card limit increase")).hasSize(384);
    }

    @Test
    @DisplayName("vectors are L2 normalised, which cosine distance requires")
    void producesUnitVectors() {
        assertThat(norm(client.embed("anti money laundering policy")))
                .isCloseTo(1.0, within(1e-5));
    }

    @Test
    @DisplayName("the same text always gives the same vector")
    void isDeterministic() {
        assertThat(client.embed("savings account opening"))
                .isEqualTo(client.embed("savings account opening"));
    }

    @Test
    @DisplayName("overlapping wording scores higher than unrelated wording")
    void similarTextScoresHigher() {
        float[] query = client.embed("how do I increase my credit card limit");
        float[] related = client.embed("credit card limit increase request procedure");
        float[] unrelated = client.embed("office parking registration for staff vehicles");

        assertThat(cosine(query, related)).isGreaterThan(cosine(query, unrelated));
    }

    @ParameterizedTest
    @ValueSource(strings = {"", "   "})
    @DisplayName("blank input still yields a usable unit vector rather than zeros")
    void handlesBlankInput(String input) {
        float[] vector = client.embed(input);
        assertThat(vector).hasSize(384);
        assertThat(norm(vector)).isCloseTo(1.0, within(1e-5));
    }

    @Test
    @DisplayName("null input does not throw")
    void handlesNullInput() {
        assertThat(norm(client.embed(null))).isCloseTo(1.0, within(1e-5));
    }

    @Test
    @DisplayName("word order changes the vector, because bigrams are included")
    void isSensitiveToWordOrder() {
        assertThat(client.embed("credit limit")).isNotEqualTo(client.embed("limit credit"));
    }
}
