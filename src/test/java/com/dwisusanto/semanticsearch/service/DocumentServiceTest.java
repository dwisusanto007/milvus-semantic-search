package com.dwisusanto.semanticsearch.service;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.inOrder;
import static org.mockito.Mockito.when;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.InOrder;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;

import com.dwisusanto.semanticsearch.config.MilvusProperties;
import com.dwisusanto.semanticsearch.embedding.EmbeddingClient;
import com.dwisusanto.semanticsearch.exception.VectorStoreException;
import com.dwisusanto.semanticsearch.web.dto.IngestRequest;
import com.dwisusanto.semanticsearch.web.dto.IngestResponse;
import com.dwisusanto.semanticsearch.web.dto.SearchRequest;
import com.dwisusanto.semanticsearch.web.dto.SearchResponse;

import io.milvus.v2.client.MilvusClientV2;
import io.milvus.v2.service.vector.request.DeleteReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.response.DeleteResp;
import io.milvus.v2.service.vector.response.InsertResp;
import io.milvus.v2.service.vector.response.SearchResp;

/**
 * Service behaviour with Milvus mocked out.
 *
 * <p>These assertions are about the contract this service owes the rest of the
 * system: replace on re-ingest, push the category filter down to Milvus, and fail
 * with a typed exception instead of leaking the SDK's own errors.
 */
@ExtendWith(MockitoExtension.class)
class DocumentServiceTest {

    @Mock
    private MilvusClientV2 client;

    @Mock
    private EmbeddingClient embeddingClient;

    private DocumentService service;

    @BeforeEach
    void setUp() {
        MilvusProperties properties = new MilvusProperties();
        properties.getCollection().setName("test_collection");
        properties.getCollection().setDimension(4);
        service = new DocumentService(client, embeddingClient, properties);
    }

    private static IngestRequest ingestRequest() {
        return new IngestRequest("DOC-1", "Credit policy", "Limit increases need approval.", "credit-policy");
    }

    @Test
    @DisplayName("ingest deletes the old row before inserting, so a re-ingest replaces")
    void ingestDeletesBeforeInsert() {
        when(embeddingClient.embed(any())).thenReturn(new float[]{0.1f, 0.2f, 0.3f, 0.4f});
        when(client.delete(any(DeleteReq.class))).thenReturn(DeleteResp.builder().deleteCnt(1).build());
        when(client.insert(any(InsertReq.class))).thenReturn(InsertResp.builder().InsertCnt(1L).build());

        IngestResponse response = service.ingest(ingestRequest());

        assertThat(response.documentId()).isEqualTo("DOC-1");
        assertThat(response.insertedCount()).isEqualTo(1);

        // Order matters. Insert before delete would wipe the row just written.
        InOrder inOrder = inOrder(client);
        inOrder.verify(client).delete(any(DeleteReq.class));
        inOrder.verify(client).insert(any(InsertReq.class));
    }

    @Test
    @DisplayName("a category narrows the search with a Milvus filter expression")
    void searchAppliesCategoryFilter() {
        when(embeddingClient.embed(any())).thenReturn(new float[]{0.1f, 0.2f, 0.3f, 0.4f});
        when(client.search(any(SearchReq.class)))
                .thenReturn(SearchResp.builder().searchResults(List.of(List.of())).build());

        service.search(new SearchRequest("limit increase", 3, "credit-policy"));

        ArgumentCaptor<SearchReq> captor = ArgumentCaptor.forClass(SearchReq.class);
        org.mockito.Mockito.verify(client).search(captor.capture());

        assertThat(captor.getValue().getFilter()).isEqualTo("category == \"credit-policy\"");
        assertThat(captor.getValue().getTopK()).isEqualTo(3);
    }

    @Test
    @DisplayName("no category means no filter is sent")
    void searchWithoutCategorySendsNoFilter() {
        when(embeddingClient.embed(any())).thenReturn(new float[]{0.1f, 0.2f, 0.3f, 0.4f});
        when(client.search(any(SearchReq.class)))
                .thenReturn(SearchResp.builder().searchResults(List.of(List.of())).build());

        service.search(new SearchRequest("limit increase", null, null));

        ArgumentCaptor<SearchReq> captor = ArgumentCaptor.forClass(SearchReq.class);
        org.mockito.Mockito.verify(client).search(captor.capture());

        assertThat(captor.getValue().getFilter()).isNullOrEmpty();
        // topK falls back to the documented default of 5.
        assertThat(captor.getValue().getTopK()).isEqualTo(5);
    }

    @Test
    @DisplayName("a quote in the category cannot break the filter expression")
    void searchEscapesQuotesInCategory() {
        when(embeddingClient.embed(any())).thenReturn(new float[]{0.1f, 0.2f, 0.3f, 0.4f});
        when(client.search(any(SearchReq.class)))
                .thenReturn(SearchResp.builder().searchResults(List.of(List.of())).build());

        service.search(new SearchRequest("anything", 5, "cre\"dit"));

        ArgumentCaptor<SearchReq> captor = ArgumentCaptor.forClass(SearchReq.class);
        org.mockito.Mockito.verify(client).search(captor.capture());

        assertThat(captor.getValue().getFilter()).isEqualTo("category == \"cre\\\"dit\"");
    }

    @Test
    @DisplayName("hits are mapped out of the Milvus entity map")
    void searchMapsHits() {
        when(embeddingClient.embed(any())).thenReturn(new float[]{0.1f, 0.2f, 0.3f, 0.4f});

        SearchResp.SearchResult result = SearchResp.SearchResult.builder()
                .score(0.87f)
                .entity(Map.of(
                        "document_id", "DOC-1",
                        "title", "Credit policy",
                        "category", "credit-policy",
                        "content", "Limit increases need approval."))
                .build();

        when(client.search(any(SearchReq.class)))
                .thenReturn(SearchResp.builder().searchResults(List.of(List.of(result))).build());

        SearchResponse response = service.search(new SearchRequest("limit increase", 5, null));

        assertThat(response.returned()).isEqualTo(1);
        assertThat(response.hits().get(0).documentId()).isEqualTo("DOC-1");
        assertThat(response.hits().get(0).title()).isEqualTo("Credit policy");
        assertThat(response.hits().get(0).score()).isEqualTo(0.87f);
    }

    @Test
    @DisplayName("an SDK failure surfaces as VectorStoreException, not a raw SDK error")
    void wrapsSdkFailures() {
        when(embeddingClient.embed(any())).thenReturn(new float[]{0.1f, 0.2f, 0.3f, 0.4f});
        when(client.search(any(SearchReq.class))).thenThrow(new RuntimeException("connection refused"));

        assertThatThrownBy(() -> service.search(new SearchRequest("anything", 5, null)))
                .isInstanceOf(VectorStoreException.class)
                .hasMessageContaining("Search failed");
    }
}
