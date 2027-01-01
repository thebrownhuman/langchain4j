package dev.langchain4j.store.embedding.infinispan;

import static dev.langchain4j.store.embedding.filter.Filter.not;
import static dev.langchain4j.store.embedding.filter.MetadataFilterBuilder.metadataKey;
import static org.assertj.core.api.Assertions.assertThat;
import static org.infinispan.testcontainers.InfinispanContainer.IMAGE_BASENAME;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2q.AllMiniLmL6V2QuantizedEmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.EmbeddingStoreWithRemovalIT;
import dev.langchain4j.store.embedding.filter.Filter;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import org.infinispan.client.hotrod.configuration.ConfigurationBuilder;
import org.infinispan.commons.util.Version;
import org.infinispan.testcontainers.InfinispanContainer;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

class InfinispanEmbeddingStoreRemovalIT extends EmbeddingStoreWithRemovalIT {

    static InfinispanContainer infinispan = new InfinispanContainer(IMAGE_BASENAME + ":" + Version.getVersion());
    EmbeddingModel embeddingModel = new AllMiniLmL6V2QuantizedEmbeddingModel();
    EmbeddingStore<TextSegment> embeddingStore;

    @BeforeAll
    static void beforeAll() {
        infinispan.start();
    }

    @AfterAll
    static void afterAll() {
        infinispan.stop();
    }

    @BeforeEach
    void createEmbeddingStore() {
        ConfigurationBuilder builder = new ConfigurationBuilder();
        builder.uri(infinispan.getConnectionURI());
        builder.socketTimeout(5000);
        builder.maxRetries(10);
        InfinispanEmbeddingStore embeddingStoreInf = InfinispanEmbeddingStore.builder()
                .cacheName("my-cache")
                .dimension(embeddingModel.dimension())
                .infinispanConfigBuilder(builder)
                .distance(10)
                .build();
        embeddingStoreInf.clearCache();
        embeddingStore = embeddingStoreInf;
    }

    @AfterEach
    void removeDataStore() {
        if (embeddingStore != null) {
            embeddingStore.removeAll();
        }
    }

    @Override
    protected EmbeddingStore<TextSegment> embeddingStore() {
        return embeddingStore;
    }

    @Override
    protected EmbeddingModel embeddingModel() {
        return embeddingModel;
    }

    static Stream<Arguments> filters() {
        return Stream.of(
                Arguments.of(metadataKey("color").isIn("red"), List.of("a", "b")),
                Arguments.of(metadataKey("color").isNotIn("red"), List.of("c", "d", "e")),
                Arguments.of(metadataKey("color").isNotIn("red", "blue"), List.of("d", "e")),
                Arguments.of(metadataKey("color").isNotEqualTo("red"), List.of("c", "d", "e")),
                Arguments.of(not(metadataKey("color").isIn("red")), List.of("c", "d", "e")),
                Arguments.of(
                        metadataKey("color")
                                .isIn("red", "blue")
                                .and(metadataKey("size").isIn(1, 2)),
                        List.of("b")));
    }

    @ParameterizedTest
    @MethodSource("filters")
    void should_search_and_remove_the_same_embeddings(Filter filter, List<String> expectedIds) {
        // given
        Map<String, Metadata> metadata = new LinkedHashMap<>();
        metadata.put("a", Metadata.from("color", "red"));
        metadata.put("b", Metadata.from("color", "red").put("size", 1));
        metadata.put("c", Metadata.from("color", "blue").put("background", "red"));
        metadata.put("d", Metadata.from("background", "red"));
        metadata.put("e", new Metadata());

        List<String> ids = List.copyOf(metadata.keySet());
        List<TextSegment> segments =
                ids.stream().map(id -> TextSegment.from(id, metadata.get(id))).toList();
        embeddingStore.addAll(ids, embeddingModel.embedAll(segments).content(), segments);

        // when
        List<String> foundIds = ids(filter);
        embeddingStore.removeAll(filter);

        // then
        assertThat(foundIds).containsExactlyInAnyOrderElementsOf(expectedIds);
        assertThat(((InfinispanEmbeddingStore) embeddingStore).getRemoteCache().keySet())
                .containsExactlyInAnyOrderElementsOf(
                        ids.stream().filter(id -> !expectedIds.contains(id)).toList());
    }

    private List<String> ids(Filter filter) {
        EmbeddingSearchRequest request = EmbeddingSearchRequest.builder()
                .queryEmbedding(embeddingModel.embed("a").content())
                .filter(filter)
                .maxResults(10)
                .build();
        return embeddingStore.search(request).matches().stream()
                .map(EmbeddingMatch::embeddingId)
                .toList();
    }
}
