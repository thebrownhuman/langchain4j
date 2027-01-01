package dev.langchain4j.store.embedding.azure.cosmos.nosql;

import static org.assertj.core.api.Assertions.assertThatCode;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

import com.azure.cosmos.CosmosAsyncContainer;
import com.azure.cosmos.models.CosmosBulkItemResponse;
import com.azure.cosmos.models.CosmosBulkOperationResponse;
import com.azure.cosmos.models.CosmosItemOperation;
import dev.langchain4j.data.embedding.Embedding;
import java.lang.reflect.Field;
import java.util.List;
import java.util.function.Function;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import reactor.core.publisher.Flux;

/**
 * The container is mocked, so no Azure credentials are required.
 */
class AzureCosmosDbNoSqlBulkErrorsTest {

    private static final Embedding EMBEDDING = Embedding.from(new float[] {1, 2});

    private AbstractAzureCosmosDBNoSqlEmbeddingStore store;
    private CosmosAsyncContainer container;

    @BeforeEach
    void setUp() throws Exception {
        store = new AbstractAzureCosmosDBNoSqlEmbeddingStore();
        container = mock(CosmosAsyncContainer.class);
        setField("container", container);
        setField("partitionKeyPath", "/id");
        setField("searchQueryType", AzureCosmosDBSearchQueryType.VECTOR);
    }

    @ParameterizedTest
    @ValueSource(ints = {400, 413, 429, 503})
    void should_fail_when_a_document_is_not_added(int status) {
        respond(operation -> response(operation, "2".equals(id(operation)) ? status : 201));

        assertThatThrownBy(() -> store.addAll(List.of("1", "2"), List.of(EMBEDDING, EMBEDDING), null))
                .isInstanceOf(AzureCosmosDBNoSqlRuntimeException.class)
                .hasMessage("Failed to add document with id: 2, status: " + status);
    }

    @Test
    void should_fail_when_the_request_to_add_documents_fails() {
        Exception exception = new IllegalStateException("request is too large");
        respond(operation -> failure(operation, exception));

        assertThatThrownBy(() -> store.add("1", EMBEDDING))
                .isInstanceOf(AzureCosmosDBNoSqlRuntimeException.class)
                .hasMessage("Failed to add document with id: 1")
                .hasCause(exception);
    }

    @Test
    void should_fail_when_a_document_already_exists() {
        respond(operation -> response(operation, 409));

        assertThatThrownBy(() -> store.add("1", EMBEDDING)).hasMessage("Duplicate document id: 1");
    }

    @ParameterizedTest
    @ValueSource(ints = {403, 429, 503})
    void should_fail_when_a_document_is_not_removed(int status) {
        respond(operation -> response(operation, "2".equals(id(operation)) ? status : 204));

        assertThatThrownBy(() -> store.removeAll(List.of("1", "2")))
                .isInstanceOf(AzureCosmosDBNoSqlRuntimeException.class)
                .hasMessage("Failed to delete document with id: 2, status: " + status);
    }

    @Test
    void should_fail_when_the_request_to_remove_documents_fails() {
        Exception exception = new IllegalStateException("timeout");
        respond(operation -> failure(operation, exception));

        assertThatThrownBy(() -> store.removeAll(List.of("1")))
                .isInstanceOf(AzureCosmosDBNoSqlRuntimeException.class)
                .hasMessage("Failed to delete document with id: 1")
                .hasCause(exception);
    }

    @Test
    void should_not_fail_when_a_document_to_remove_does_not_exist() {
        respond(operation -> response(operation, "1".equals(id(operation)) ? 404 : 204));

        assertThatCode(() -> store.removeAll(List.of("1", "2"))).doesNotThrowAnyException();
    }

    private void respond(Function<CosmosItemOperation, CosmosBulkOperationResponse<Object>> responses) {
        when(container.executeBulkOperations(any()))
                .thenAnswer(invocation ->
                        invocation.<Flux<CosmosItemOperation>>getArgument(0).map(responses));
    }

    private static String id(CosmosItemOperation operation) {
        // the partition key is the id
        return operation.getPartitionKeyValue().toString().replaceAll("[\\[\\]\"]", "");
    }

    private static CosmosBulkOperationResponse<Object> response(CosmosItemOperation operation, int status) {
        CosmosBulkItemResponse itemResponse = mock(CosmosBulkItemResponse.class);
        when(itemResponse.getStatusCode()).thenReturn(status);
        when(itemResponse.isSuccessStatusCode()).thenReturn(status < 300);
        CosmosBulkOperationResponse<Object> response = failure(operation, null);
        when(response.getResponse()).thenReturn(itemResponse);
        return response;
    }

    private static CosmosBulkOperationResponse<Object> failure(CosmosItemOperation operation, Exception exception) {
        CosmosBulkOperationResponse<Object> response = mock();
        when(response.getOperation()).thenReturn(operation);
        when(response.getException()).thenReturn(exception);
        return response;
    }

    private void setField(String name, Object value) throws Exception {
        Field field = AbstractAzureCosmosDBNoSqlEmbeddingStore.class.getDeclaredField(name);
        field.setAccessible(true);
        field.set(store, value);
    }
}
