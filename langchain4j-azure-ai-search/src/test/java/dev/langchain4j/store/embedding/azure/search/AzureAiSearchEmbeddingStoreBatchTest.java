package dev.langchain4j.store.embedding.azure.search;

import static java.util.stream.Collectors.toList;
import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.atLeastOnce;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import com.azure.core.credential.AzureKeyCredential;
import com.azure.search.documents.SearchClient;
import com.azure.search.documents.models.IndexDocumentsBatch;
import com.azure.search.documents.models.IndexDocumentsResult;
import com.azure.search.documents.models.IndexingResult;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import java.io.IOException;
import java.util.Collections;
import java.util.List;
import java.util.stream.IntStream;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;

class AzureAiSearchEmbeddingStoreBatchTest {

    private static final int MAX_REQUEST_BYTES = 16_000_000;

    private final SearchClient searchClient = mock(SearchClient.class);
    private final AzureAiSearchEmbeddingStore store =
            new AzureAiSearchEmbeddingStore("http://localhost", new AzureKeyCredential("TEST"), false, 3, null, null);

    @BeforeEach
    void setUp() {
        store.searchClient = searchClient;
        IndexDocumentsResult result = mock(IndexDocumentsResult.class);
        when(result.getResults()).thenReturn(List.of());
        when(searchClient.indexDocuments(any())).thenReturn(result);
    }

    @Test
    void should_add_at_most_1000_documents_per_request() {
        List<String> ids = ids(2500);

        store.addAll(ids, Collections.nCopies(2500, embedding(3)), null);

        assertThat(requests()).extracting(batch -> batch.getActions().size()).containsExactly(1000, 1000, 500);
        assertThat(sentIds()).isEqualTo(ids);
    }

    @Test
    void should_add_at_most_16_MB_per_request() {
        List<String> ids = ids(900);
        TextSegment segment = TextSegment.from("text ".repeat(200));
        segment.metadata().put("source", "document.pdf");

        store.addAll(ids, Collections.nCopies(900, embedding(3072)), Collections.nCopies(900, segment));

        assertThat(requests()).hasSizeGreaterThan(1);
        assertThat(requests())
                .allSatisfy(batch -> assertThat(sizeInBytes(batch)).isLessThan(MAX_REQUEST_BYTES));
        assertThat(sentIds()).isEqualTo(ids);
    }

    @Test
    void should_add_in_one_request_when_possible() {
        store.addAll(ids(1000), Collections.nCopies(1000, embedding(3)), null);

        assertThat(requests()).hasSize(1);
    }

    @Test
    void should_fail_when_a_document_of_a_later_request_is_not_added() {
        IndexDocumentsResult success = mock(IndexDocumentsResult.class);
        when(success.getResults()).thenReturn(List.of());
        IndexingResult failed = mock(IndexingResult.class);
        when(failed.isSucceeded()).thenReturn(false);
        when(failed.getErrorMessage()).thenReturn("too many requests");
        IndexDocumentsResult failure = mock(IndexDocumentsResult.class);
        when(failure.getResults()).thenReturn(List.of(failed));
        when(searchClient.indexDocuments(any())).thenReturn(success, failure);

        assertThatThrownBy(() -> store.addAll(ids(1001), Collections.nCopies(1001, embedding(3)), null))
                .isInstanceOf(AzureAiSearchRuntimeException.class)
                .hasMessage("Failed to add embedding: too many requests");
    }

    @Test
    void should_remove_at_most_1000_documents_per_request() {
        List<String> ids = ids(2001);

        store.removeAll(ids);

        assertThat(requests()).extracting(batch -> batch.getActions().size()).containsExactly(1000, 1000, 1);
        assertThat(sentIds()).isEqualTo(ids);
    }

    private static List<String> ids(int count) {
        return IntStream.range(0, count).mapToObj(i -> "id-" + i).collect(toList());
    }

    private static Embedding embedding(int dimension) {
        float[] vector = new float[dimension];
        for (int i = 0; i < dimension; i++) {
            vector[i] = -1f / (i + 7);
        }
        return Embedding.from(vector);
    }

    private List<IndexDocumentsBatch> requests() {
        ArgumentCaptor<IndexDocumentsBatch> requests = ArgumentCaptor.captor();
        verify(searchClient, atLeastOnce()).indexDocuments(requests.capture());
        return requests.getAllValues();
    }

    private List<String> sentIds() {
        return requests().stream()
                .flatMap(batch -> batch.getActions().stream())
                .map(action -> (String) action.getAdditionalProperties().get("id"))
                .collect(toList());
    }

    private static int sizeInBytes(IndexDocumentsBatch batch) throws IOException {
        return batch.toJsonBytes().length;
    }
}
