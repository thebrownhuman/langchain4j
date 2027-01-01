package dev.langchain4j.agentic.patterns.debate;

import static dev.langchain4j.agentic.patterns.debate.DebatePlanner.DEBATE_CONTEXT_KEY;
import static org.assertj.core.api.Assertions.assertThat;

import dev.langchain4j.agentic.Agent;
import dev.langchain4j.agentic.AgenticServices;
import dev.langchain4j.agentic.UntypedAgent;
import dev.langchain4j.service.V;
import java.util.List;
import java.util.Map;
import java.util.Queue;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;

class DebatePlannerTest {

    /** Without an explicit name, the name of an agent is the one of its method: "debate" for all the debaters. */
    public static class Optimist {

        @Agent(outputKey = "optimist")
        public String debate(@V("question") String question) {
            return "yes";
        }
    }

    public static class Pessimist {

        private final List<String> answers;
        private final AtomicInteger round = new AtomicInteger();

        Pessimist(String... answers) {
            this.answers = List.of(answers);
        }

        @Agent(outputKey = "pessimist")
        public String debate(@V("question") String question) {
            return answers.get(round.getAndIncrement());
        }
    }

    public static class Judge {

        private final Queue<String> contexts = new ConcurrentLinkedQueue<>();

        @Agent(outputKey = "verdict")
        public String judge(@V(DEBATE_CONTEXT_KEY) String debateContext) {
            contexts.add(debateContext);
            return "done";
        }
    }

    @Test
    void should_debate_until_debaters_with_the_same_name_agree() {
        Pessimist pessimist = new Pessimist("no", "maybe", "yes", "unused");
        Judge judge = new Judge();

        Object verdict = debate(new DebatePlanner(4), new Optimist(), pessimist, judge)
                .invoke(Map.of("question", "Will it work?"));

        assertThat(verdict).isEqualTo("done");
        assertThat(pessimist.round).hasValue(3);
    }

    @Test
    void should_give_the_messages_of_all_debaters_with_the_same_name_to_the_judge() {
        Judge judge = new Judge();

        debate(new DebatePlanner(1), new Optimist(), new Pessimist("no"), judge)
                .invoke(Map.of("question", "Will it work?"));

        assertThat(judge.contexts).containsExactly("debate: \"yes\"\ndebate: \"no\"");
    }

    private static UntypedAgent debate(DebatePlanner planner, Object... subagents) {
        return AgenticServices.plannerBuilder()
                .subAgents(subagents)
                .outputKey("verdict")
                .planner(() -> planner)
                .build();
    }
}
