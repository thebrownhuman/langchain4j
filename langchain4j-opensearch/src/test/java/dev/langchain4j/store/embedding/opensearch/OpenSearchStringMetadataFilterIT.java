package dev.langchain4j.store.embedding.opensearch;

import static dev.langchain4j.internal.Utils.randomUUID;
import static dev.langchain4j.store.embedding.TestUtils.awaitUntilAsserted;
import static dev.langchain4j.store.embedding.filter.Filter.not;
import static dev.langchain4j.store.embedding.filter.MetadataFilterBuilder.metadataKey;
import static org.assertj.core.api.Assertions.assertThat;

import dev.langchain4j.data.document.Metadata;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.store.embedding.EmbeddingSearchRequest;
import dev.langchain4j.store.embedding.filter.Filter;
import java.io.IOException;
import java.net.URISyntaxException;
import java.util.ArrayList;
import java.util.List;
import java.util.stream.Stream;
import org.apache.hc.core5.http.HttpHost;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import org.opensearch.client.json.jackson.JacksonJsonpMapper;
import org.opensearch.client.opensearch.OpenSearchClient;
import org.opensearch.client.opensearch._types.mapping.DynamicMapping;
import org.opensearch.client.transport.httpclient5.ApacheHttpClient5TransportBuilder;
import org.opensearch.testcontainers.OpensearchContainer;
import org.testcontainers.junit.jupiter.Container;
import org.testcontainers.junit.jupiter.Testcontainers;
import org.testcontainers.utility.DockerImageName;

@Testcontainers
class OpenSearchStringMetadataFilterIT {

    @Container
    static OpensearchContainer<?> opensearch =
            new OpensearchContainer<>(DockerImageName.parse("opensearchproject/opensearch:2.10.0"));

    private static final Embedding EMBEDDING = Embedding.from(new float[] {1, 2, 3});
    private static final String LONG_URL = "https://example.com/" + "a".repeat(300);

    private static OpenSearchClient client;

    private String indexName;
    private OpenSearchEmbeddingStore store;
    private final List<TextSegment> added = new ArrayList<>();

    @BeforeAll
    static void createClient() throws URISyntaxException {
        client = new OpenSearchClient(ApacheHttpClient5TransportBuilder.builder(
                        HttpHost.create(opensearch.getHttpHostAddress()))
                .setMapper(new JacksonJsonpMapper())
                // opensearch-java decompresses gzip responses itself; httpclient5 5.6+ would do it a second time
                .setRequestConfigCallback(requestConfig -> requestConfig.setContentCompressionEnabled(false))
                .build());
    }

    @BeforeEach
    void createStore() {
        indexName = randomUUID();
        store = OpenSearchEmbeddingStore.builder()
                .openSearchClient(client)
                .indexName(indexName)
                .build();
    }

    @AfterEach
    void dropIndex() {
        store.removeAll();
    }

    @ParameterizedTest
    @MethodSource
    void should_compare_date_like_strings(Filter filter) {
        add("2024-01-15", new Metadata().put("date", "2024-01-15"));
        add("2024-02-01", new Metadata().put("date", "2024-02-01"));
        add("2024-03-10", new Metadata().put("date", "2024-03-10"));
        add("no date", new Metadata().put("other", "2024-02-01"));

        assertSameResultAsFilterTest(filter);
    }

    static Stream<Filter> should_compare_date_like_strings() {
        return Stream.of(
                metadataKey("date").isEqualTo("2024-02-01"),
                metadataKey("date").isNotEqualTo("2024-02-01"),
                metadataKey("date").isIn("2024-01-15", "2024-02-01"),
                metadataKey("date").isNotIn("2024-01-15", "2024-02-01"),
                metadataKey("date").isGreaterThan("2024-02-01"),
                metadataKey("date").isGreaterThanOrEqualTo("2024-02-01"),
                metadataKey("date").isLessThan("2024-02-01"),
                metadataKey("date").isLessThanOrEqualTo("2024-02-01"),
                not(metadataKey("date").isLessThan("2024-02-01")));
    }

    @ParameterizedTest
    @MethodSource
    void should_compare_strings_longer_than_256_characters(Filter filter) {
        add("long", new Metadata().put("url", LONG_URL));
        add("other long", new Metadata().put("url", LONG_URL + "b"));
        add("short", new Metadata().put("url", "https://example.com"));

        assertSameResultAsFilterTest(filter);
    }

    static Stream<Filter> should_compare_strings_longer_than_256_characters() {
        return Stream.of(
                metadataKey("url").isEqualTo(LONG_URL),
                metadataKey("url").isNotEqualTo(LONG_URL),
                metadataKey("url").isIn(LONG_URL, "https://example.com"),
                metadataKey("url").isNotIn(LONG_URL, "https://example.com"));
    }

    @ParameterizedTest
    @MethodSource
    void should_compare_the_whole_string_in_ranges(Filter filter) {
        for (String title : List.of("Zebra", "apple", "Hello World", "mango pie", "m")) {
            add(title, new Metadata().put("title", title));
        }

        assertSameResultAsFilterTest(filter);
    }

    static Stream<Filter> should_compare_the_whole_string_in_ranges() {
        return Stream.of(
                metadataKey("title").isGreaterThan("m"),
                metadataKey("title").isGreaterThanOrEqualTo("m"),
                metadataKey("title").isLessThan("m"),
                metadataKey("title").isLessThanOrEqualTo("Hello World"),
                not(metadataKey("title").isGreaterThan("Hello")));
    }

    @Test
    void should_not_remove_entries_with_the_date_to_keep() {
        add("stale", new Metadata().put("ingested_on", "2024-01-15"));
        add("fresh", new Metadata().put("ingested_on", "2024-02-01"));
        awaitUntilAsserted(() -> assertThat(search(null)).containsExactlyInAnyOrder("stale", "fresh"));

        store.removeAll(metadataKey("ingested_on").isNotEqualTo("2024-02-01"));

        awaitUntilAsserted(() -> assertThat(search(null)).containsExactly("fresh"));
    }

    @Test
    void should_store_very_long_strings() {
        // "字" takes 3 bytes in UTF-8, so as a single term this value would be over the limit of Lucene (32766 bytes)
        add("very long", new Metadata().put("content", "字".repeat(20_000)));

        awaitUntilAsserted(() -> assertThat(search(null)).containsExactly("very long"));
    }

    @Test
    void should_still_compare_date_ranges_in_an_index_created_by_an_older_version() throws IOException {
        client.indices()
                .create(c -> c.index(indexName)
                        .settings(s -> s.knn(true))
                        .mappings(m -> m.properties("text", p -> p.text(t -> t))
                                .properties("vector", p -> p.knnVector(k -> k.dimension(3)))
                                .properties("metadata", p -> p.object(o -> o.dynamic(DynamicMapping.True)))));
        add("2024-01-15", new Metadata().put("date", "2024-01-15"));
        add("2024-02-01", new Metadata().put("date", "2024-02-01"));
        add("2024-03-10", new Metadata().put("date", "2024-03-10"));
        awaitUntilAsserted(() -> assertThat(search(null)).hasSize(3));

        assertThat(search(metadataKey("date").isGreaterThan("2024-02-01"))).containsExactly("2024-03-10");
        assertThat(search(metadataKey("date").isGreaterThanOrEqualTo("2024-02-01")))
                .containsExactlyInAnyOrder("2024-02-01", "2024-03-10");
        assertThat(search(metadataKey("date").isLessThan("2024-02-01"))).containsExactly("2024-01-15");
        assertThat(search(metadataKey("date").isLessThanOrEqualTo("2024-02-01")))
                .containsExactlyInAnyOrder("2024-01-15", "2024-02-01");
    }

    private void add(String text, Metadata metadata) {
        TextSegment segment = TextSegment.from(text, metadata);
        added.add(segment);
        store.add(EMBEDDING, segment);
    }

    private void assertSameResultAsFilterTest(Filter filter) {
        awaitUntilAsserted(() -> assertThat(search(null)).hasSize(added.size()));

        List<String> expected = added.stream()
                .filter(segment -> filter.test(segment.metadata()))
                .map(TextSegment::text)
                .toList();
        assertThat(search(filter)).containsExactlyInAnyOrderElementsOf(expected);
    }

    private List<String> search(Filter filter) {
        return store
                .search(EmbeddingSearchRequest.builder()
                        .queryEmbedding(EMBEDDING)
                        .maxResults(10)
                        .filter(filter)
                        .build())
                .matches()
                .stream()
                .map(match -> match.embedded().text())
                .toList();
    }
}
