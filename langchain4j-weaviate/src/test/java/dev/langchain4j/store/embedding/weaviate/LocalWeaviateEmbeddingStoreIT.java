package dev.langchain4j.store.embedding.weaviate;

import static dev.langchain4j.internal.Utils.randomUUID;
import static dev.langchain4j.store.embedding.TestUtils.awaitUntilAsserted;
import static org.assertj.core.api.Assertions.assertThat;

import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2q.AllMiniLmL6V2QuantizedEmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.EmbeddingStoreIT;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;
import org.testcontainers.weaviate.WeaviateContainer;

@Testcontainers
class LocalWeaviateEmbeddingStoreIT extends EmbeddingStoreIT {

    @Container
    static WeaviateContainer weaviate = new WeaviateContainer("semitechnologies/weaviate:latest")
            .withEnv("QUERY_DEFAULTS_LIMIT", "25")
            .withEnv("DEFAULT_VECTORIZER_MODULE", "none")
            .withEnv("CLUSTER_HOSTNAME", "node1");

    static final List<String> METADATA_KEYS = Arrays.asList(
            "string_empty",
            "string_space",
            "string_abc",
            "uuid",
            "integer_min",
            "integer_minus_1",
            "integer_0",
            "integer_1",
            "integer_max",
            "long_min",
            "long_minus_1",
            "long_0",
            "long_1",
            "long_1746714878034235396",
            "long_max",
            "float_min",
            "float_minus_1",
            "float_0",
            "float_1",
            "float_123",
            "float_max",
            "double_minus_1",
            "double_0",
            "double_1",
            "double_123");

    private final EmbeddingStore<TextSegment> embeddingStore = WeaviateEmbeddingStore.builder()
            .scheme("http")
            .host(weaviate.getHost())
            .port(weaviate.getFirstMappedPort())
            .objectClass("Test" + randomUUID().replace("-", ""))
            .metadataKeys(METADATA_KEYS)
            .build();

    EmbeddingModel embeddingModel = new AllMiniLmL6V2QuantizedEmbeddingModel();

    @Override
    protected EmbeddingStore<TextSegment> embeddingStore() {
        return embeddingStore;
    }

    @Override
    protected EmbeddingModel embeddingModel() {
        return embeddingModel;
    }

    @Override
    protected void clearStore() {
        embeddingStore.removeAll();
    }

    @Test
    void should_avoid_duplicates_by_default() {
        // given
        TextSegment segment1 = TextSegment.from("first text");
        TextSegment segment2 = TextSegment.from("second text");
        List<Embedding> embeddings =
                embeddingModel().embedAll(List.of(segment1, segment2)).content();

        // when
        List<String> ids = embeddingStore().addAll(embeddings, List.of(segment1, segment2));
        List<String> idsOfSameSegments = embeddingStore().addAll(embeddings, List.of(segment1, segment2));
        String idOfSameSegment = embeddingStore().add(embeddings.get(0), segment1);

        // then
        assertThat(idsOfSameSegments).isEqualTo(ids);
        assertThat(idOfSameSegment).isEqualTo(ids.get(0));
        awaitUntilAsserted(() -> assertThat(getAllEmbeddings())
                .extracting(EmbeddingMatch::embeddingId)
                .containsExactlyInAnyOrderElementsOf(ids));
    }

    @Test
    void should_not_avoid_duplicates_when_disabled() {
        // given
        EmbeddingStore<TextSegment> store = WeaviateEmbeddingStore.builder()
                .scheme("http")
                .host(weaviate.getHost())
                .port(weaviate.getFirstMappedPort())
                .objectClass("Test" + randomUUID().replace("-", ""))
                .avoidDups(false)
                .build();
        TextSegment segment = TextSegment.from("first text");
        Embedding embedding = embeddingModel().embed(segment).content();

        // when
        String id1 = store.addAll(List.of(embedding), List.of(segment)).get(0);
        String id2 = store.addAll(List.of(embedding), List.of(segment)).get(0);

        // then
        assertThat(id1).isNotEqualTo(id2);
        awaitUntilAsserted(() -> assertThat(store.search(EmbeddingSearchRequest.builder()
                                .queryEmbedding(embedding)
                                .maxResults(10)
                                .build())
                        .matches())
                .extracting(EmbeddingMatch::embeddingId)
                .containsExactlyInAnyOrder(id1, id2));
    }
}
