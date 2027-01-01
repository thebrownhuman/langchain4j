package dev.langchain4j.store.embedding.couchbase;

import static dev.langchain4j.internal.Utils.randomUUID;
import static dev.langchain4j.store.embedding.TestUtils.awaitUntilAsserted;
import static org.assertj.core.api.Assertions.assertThat;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.EmbeddingStoreWithRemovalIT;
import java.util.List;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

class CouchbaseEmbeddingStoreRemovalIT extends EmbeddingStoreWithRemovalIT {

    @Override
    protected EmbeddingStore<TextSegment> embeddingStore() {
        return CouchbaseTestUtils.containerStore();
    }

    @Override
    protected EmbeddingModel embeddingModel() {
        return CouchbaseTestUtils.embeddingModel();
    }

    @BeforeEach
    protected void clearStore() {
        embeddingStore().removeAll();
    }

    @Override
    protected boolean supportsRemoveAllByFilter() {
        return false;
    }

    @Test
    void should_ignore_unknown_ids_when_removing() {

        // given
        Embedding embedding = embeddingModel().embed("hello").content();
        String id1 = embeddingStore().add(embedding);
        String id2 = embeddingStore().add(embedding);
        String id3 = embeddingStore().add(embedding);
        awaitUntilAsserted(() -> assertThat(getAllEmbeddings()).hasSize(3));

        // when
        embeddingStore().removeAll(List.of(id1, randomUUID(), id2));
        embeddingStore().remove(id1);

        // then
        awaitUntilAsserted(() -> assertThat(getAllEmbeddings())
                .extracting(EmbeddingMatch::embeddingId)
                .containsExactly(id3));
    }
}
