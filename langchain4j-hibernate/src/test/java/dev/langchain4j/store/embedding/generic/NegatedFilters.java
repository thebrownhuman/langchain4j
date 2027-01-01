package dev.langchain4j.store.embedding.generic;

import static dev.langchain4j.store.embedding.filter.Filter.not;
import static dev.langchain4j.store.embedding.filter.MetadataFilterBuilder.metadataKey;
import static org.assertj.core.api.Assertions.assertThat;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.filter.Filter;
import java.util.List;

/**
 * Checks that a negated filter also matches the entries that don't have the metadata key.
 */
public class NegatedFilters {

    static final List<Filter> FILTERS = List.of(
            not(metadataKey("age").isIn(10, 11)),
            not(metadataKey("age").isLessThan(11)),
            not(metadataKey("age").isLessThanOrEqualTo(10)),
            not(not(not(metadataKey("age").isLessThan(11)))),
            not(metadataKey("city").isEqualTo("Paris").and(metadataKey("age").isLessThan(11))),
            not(metadataKey("city").isEqualTo("Rome").or(metadataKey("age").isLessThan(11))));

    static final List<Filter> FILTERS_WITH_OPPOSITE_RANGE = List.of(
            not(metadataKey("age").isGreaterThan(20)), not(metadataKey("age").isGreaterThanOrEqualTo(30)));

    public static void assertEntriesWithoutKeyAreMatched(EmbeddingStore<TextSegment> store, EmbeddingModel model) {
        Embedding embedding = model.embed("hello").content();
        store.add(embedding, TextSegment.from("without age", Metadata.from("city", "Paris")));
        store.add(
                embedding,
                TextSegment.from("age 10", Metadata.from("city", "Paris").put("age", 10)));
        store.add(
                embedding,
                TextSegment.from("age 30", Metadata.from("city", "Paris").put("age", 30)));

        for (Filter filter : FILTERS) {
            assertThat(search(store, embedding, filter))
                    .as("%s", filter)
                    .containsExactlyInAnyOrder("without age", "age 30");
        }
        for (Filter filter : FILTERS_WITH_OPPOSITE_RANGE) {
            assertThat(search(store, embedding, filter))
                    .as("%s", filter)
                    .containsExactlyInAnyOrder("without age", "age 10");
        }
    }

    private static List<String> search(EmbeddingStore<TextSegment> store, Embedding embedding, Filter filter) {
        EmbeddingSearchRequest request = EmbeddingSearchRequest.builder()
                .queryEmbedding(embedding)
                .filter(filter)
                .maxResults(100)
                .build();
        return store.search(request).matches().stream()
                .map(match -> match.embedded().text())
                .toList();
    }
}
