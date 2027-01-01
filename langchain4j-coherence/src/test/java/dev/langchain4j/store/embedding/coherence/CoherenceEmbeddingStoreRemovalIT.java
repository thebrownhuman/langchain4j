package dev.langchain4j.store.embedding.coherence;

import static org.assertj.core.api.Assertions.assertThat;

import com.oracle.bedrock.junit.CoherenceClusterExtension;
import com.oracle.bedrock.junit.SessionBuilders;
import com.oracle.bedrock.runtime.coherence.CoherenceClusterMember;
import com.oracle.bedrock.runtime.coherence.options.ClusterName;
import com.oracle.bedrock.runtime.coherence.options.LocalHost;
import com.oracle.bedrock.runtime.coherence.options.RoleName;
import com.oracle.bedrock.runtime.coherence.options.WellKnownAddress;
import com.oracle.bedrock.runtime.java.options.IPv4Preferred;
import com.oracle.bedrock.runtime.java.options.SystemProperty;
import com.oracle.bedrock.runtime.options.DisplayName;
import com.oracle.bedrock.testsupport.junit.TestLogsExtension;
import com.tangosol.net.Session;
import dev.langchain4j.data.embedding.Embedding;
import dev.langchain4j.data.segment.TextSegment;
import dev.langchain4j.model.embedding.EmbeddingModel;
import dev.langchain4j.model.embedding.onnx.allminilml6v2q.AllMiniLmL6V2QuantizedEmbeddingModel;
import dev.langchain4j.store.embedding.EmbeddingMatch;
import dev.langchain4j.store.embedding.EmbeddingStore;
import dev.langchain4j.store.embedding.EmbeddingStoreWithRemovalIT;
import java.util.List;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.RegisterExtension;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class CoherenceEmbeddingStoreRemovalIT extends EmbeddingStoreWithRemovalIT {

    @RegisterExtension
    static TestLogsExtension testLogs = new TestLogsExtension();

    @RegisterExtension
    static CoherenceClusterExtension cluster = new CoherenceClusterExtension()
            .with(
                    ClusterName.of("CoherenceEmbeddingStoreRemovalIT"),
                    WellKnownAddress.loopback(),
                    LocalHost.only(),
                    IPv4Preferred.autoDetect(),
                    SystemProperty.of("coherence.serializer", "pof"))
            .include(3, CoherenceClusterMember.class, DisplayName.of("storage"), RoleName.of("storage"), testLogs);

    static Session session;

    static EmbeddingModel model = new AllMiniLmL6V2QuantizedEmbeddingModel();

    static CoherenceEmbeddingStore embeddingStore;

    @BeforeAll
    static void beforeAll() {
        session = cluster.buildSession(SessionBuilders.storageDisabledMember(RoleName.of("test")));
        embeddingStore = CoherenceEmbeddingStore.builder().session(session).build();
    }

    @BeforeEach
    void clearEmbeddings() {
        embeddingStore.removeAll();
    }

    @Override
    protected EmbeddingStore<TextSegment> embeddingStore() {
        return embeddingStore;
    }

    @Override
    protected EmbeddingModel embeddingModel() {
        return model;
    }

    @ParameterizedTest
    @ValueSource(strings = {"doc", "doc#1", "a#b#2", "doc#x", "doc#"})
    void should_use_the_same_id_when_adding_and_removing(String id) {
        // given
        Embedding embedding = model.embed("text").content();
        embeddingStore.addAll(List.of(id), List.of(embedding), List.of(TextSegment.from("text")));

        // when
        embeddingStore.add(id, embedding);

        // then
        assertThat(getAllEmbeddings()).extracting(EmbeddingMatch::embeddingId).containsExactly(id);

        // when
        embeddingStore.removeAll(List.of(id));

        // then
        assertThat(getAllEmbeddings()).isEmpty();
    }

    @Test
    void should_remove_by_id_with_chunk_index() {
        // given
        Embedding embedding = model.embed("text").content();
        embeddingStore.addAll(List.of("doc", "doc#1"), List.of(embedding, embedding), null);

        // when
        embeddingStore.remove("doc#1");

        // then
        assertThat(getAllEmbeddings()).extracting(EmbeddingMatch::embeddingId).containsExactly("doc");
    }
}
