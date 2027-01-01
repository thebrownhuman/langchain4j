package dev.langchain4j.agentic.patterns;

import static org.assertj.core.api.Assertions.assertThat;

import dev.langchain4j.agentic.Agent;
import dev.langchain4j.agentic.AgenticServices;
import dev.langchain4j.agentic.UntypedAgent;
import dev.langchain4j.agentic.declarative.K;
import dev.langchain4j.agentic.declarative.TypedKey;
import dev.langchain4j.agentic.patterns.blackboard.BlackboardPlanner;
import dev.langchain4j.agentic.patterns.p2p.P2PPlanner;
import dev.langchain4j.agentic.planner.Planner;
import dev.langchain4j.service.V;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.Supplier;
import java.util.stream.Stream;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * Tests that the planners that invoke an agent when its arguments are available also invoke it when an argument that
 * is missing has a default value.
 */
class DefaultArgumentsTest {

    public static class Language implements TypedKey<String> {

        @Override
        public String defaultValue() {
            return "English";
        }
    }

    public static class Writer {

        private final List<String> invocations = new CopyOnWriteArrayList<>();

        @Agent(outputKey = "story")
        public String write(@V("topic") String topic, @K(Language.class) String language) {
            invocations.add(topic + " in " + language);
            return "story";
        }
    }

    static Stream<Arguments> planners() {
        return Stream.of(
                Arguments.of("P2PPlanner", (Supplier<Planner>) P2PPlanner::new),
                Arguments.of("BlackboardPlanner", (Supplier<Planner>) () -> new BlackboardPlanner(scope -> false)));
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("planners")
    void should_invoke_agent_with_the_default_value(String name, Supplier<Planner> planner) {
        Writer writer = new Writer();

        system(planner, writer).invoke(Map.of("topic", "dragons"));

        assertThat(writer.invocations).containsExactly("dragons in English");
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("planners")
    void should_invoke_agent_with_the_available_value(String name, Supplier<Planner> planner) {
        Writer writer = new Writer();

        system(planner, writer).invoke(Map.of("topic", "dragons", "Language", "Italian"));

        assertThat(writer.invocations).containsExactly("dragons in Italian");
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("planners")
    void should_not_invoke_agent_without_a_mandatory_argument(String name, Supplier<Planner> planner) {
        Writer writer = new Writer();

        system(planner, writer).invoke(Map.of("Language", "Italian"));

        assertThat(writer.invocations).isEmpty();
    }

    private static UntypedAgent system(Supplier<Planner> planner, Object... subagents) {
        return AgenticServices.plannerBuilder()
                .subAgents(subagents)
                .outputKey("story")
                .planner(planner)
                .build();
    }
}
