package dev.langchain4j.store.embedding.couchbase;

import static dev.langchain4j.store.embedding.TestUtils.awaitUntilAsserted;
import static org.assertj.core.api.Assertions.assertThat;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.EmbeddingStoreIT;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.testcontainers.junit.jupiter.Testcontainers;

@Testcontainers
class CouchbaseEmbeddingStoreIT extends EmbeddingStoreIT {

    @Override
    protected EmbeddingStore<TextSegment> embeddingStore() {
        return CouchbaseTestUtils.containerStore();
    }

    @Override
    protected EmbeddingModel embeddingModel() {
        return CouchbaseTestUtils.embeddingModel();
    }

    @Override
    protected void clearStore() {
        embeddingStore().removeAll();
    }

    @Test
    void should_return_more_than_10_matches() {

        // given
        List<Embedding> embeddings = new ArrayList<>();
        List<TextSegment> segments = new ArrayList<>();
        for (int i = 0; i < 30; i++) {
            TextSegment segment = TextSegment.from("segment number " + i);
            segments.add(segment);
            embeddings.add(embeddingModel().embed(segment).content());
        }
        embeddingStore().addAll(embeddings, segments);

        EmbeddingSearchRequest request = EmbeddingSearchRequest.builder()
                .queryEmbedding(embeddings.get(0))
                .maxResults(25)
                .build();

        // when-then
        awaitUntilAsserted(
                () -> assertThat(embeddingStore().search(request).matches()).hasSize(25));
    }
}
