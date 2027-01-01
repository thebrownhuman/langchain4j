package dev.langchain4j.store.embedding.pinecone;

import static java.util.stream.Collectors.toList;
import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.atLeastOnce;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import io.pinecone.clients.Index;
import io.pinecone.proto.UpsertRequest;
import io.pinecone.proto.Vector;
import io.pinecone.unsigned_indices_model.VectorWithUnsignedIndices;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;

class PineconeEmbeddingStoreBatchTest {

    private static final int MAX_UPSERT_BYTES = 2_000_000;

    private final Index index = mock(Index.class);
    private final PineconeEmbeddingStore store = new PineconeEmbeddingStore(index, "namespace", "text_segment");

    @Test
    void should_upsert_at_most_1000_records_per_request() {
        List<String> ids = ids(2500);

        store.addAll(ids, Collections.nCopies(2500, embedding(3)), null);

        List<List<VectorWithUnsignedIndices>> requests = upserts();
        assertThat(requests).extracting(List::size).containsExactly(1000, 1000, 500);
        assertThat(upsertedIds(requests)).isEqualTo(ids);
    }

    @Test
    void should_upsert_at_most_2_MB_per_request() {
        List<String> ids = ids(900);
        TextSegment segment = TextSegment.from("text ".repeat(200));
        segment.metadata().put("source", "document.pdf").put("page", 1);

        store.addAll(ids, Collections.nCopies(900, embedding(1536)), Collections.nCopies(900, segment));

        List<List<VectorWithUnsignedIndices>> requests = upserts();
        assertThat(requests).hasSize(4);
        assertThat(requests)
                .allSatisfy(request -> assertThat(serializedSize(request)).isLessThanOrEqualTo(MAX_UPSERT_BYTES));
        assertThat(upsertedIds(requests)).isEqualTo(ids);
    }

    @Test
    void should_upsert_a_record_that_is_too_large_on_its_own() {
        List<TextSegment> segments =
                List.of(TextSegment.from("a"), TextSegment.from("b".repeat(MAX_UPSERT_BYTES)), TextSegment.from("c"));

        store.addAll(ids(3), Collections.nCopies(3, embedding(3)), segments);

        assertThat(upserts()).extracting(List::size).containsExactly(1, 1, 1);
    }

    @Test
    void should_upsert_in_one_request_when_possible() {
        store.addAll(ids(1000), Collections.nCopies(1000, embedding(3)), null);

        assertThat(upserts()).extracting(List::size).containsExactly(1000);
    }

    @Test
    void should_delete_at_most_1000_ids_per_request() {
        List<String> ids = ids(2001);

        store.removeAll(ids);

        ArgumentCaptor<List<String>> requests = ArgumentCaptor.captor();
        verify(index, atLeastOnce()).deleteByIds(requests.capture(), eq("namespace"));
        assertThat(requests.getAllValues()).extracting(List::size).containsExactly(1000, 1000, 1);
        assertThat(requests.getAllValues().stream().flatMap(Collection::stream)).isEqualTo(ids);
    }

    private static List<String> ids(int count) {
        return IntStream.range(0, count).mapToObj(i -> "id-" + i).collect(toList());
    }

    private static Embedding embedding(int dimension) {
        float[] vector = new float[dimension];
        vector[0] = 1;
        return Embedding.from(vector);
    }

    private List<List<VectorWithUnsignedIndices>> upserts() {
        ArgumentCaptor<List<VectorWithUnsignedIndices>> requests = ArgumentCaptor.captor();
        verify(index, atLeastOnce()).upsert(requests.capture(), eq("namespace"));
        return requests.getAllValues();
    }

    private static List<String> upsertedIds(List<List<VectorWithUnsignedIndices>> requests) {
        return requests.stream()
                .flatMap(Collection::stream)
                .map(VectorWithUnsignedIndices::getId)
                .collect(toList());
    }

    private static int serializedSize(List<VectorWithUnsignedIndices> records) {
        UpsertRequest.Builder request = UpsertRequest.newBuilder().setNamespace("namespace");
        records.forEach(record -> request.addVectors(Vector.newBuilder()
                .setId(record.getId())
                .addAllValues(record.getValuesList())
                .setMetadata(record.getMetadata())));
        return request.build().getSerializedSize();
    }
}
