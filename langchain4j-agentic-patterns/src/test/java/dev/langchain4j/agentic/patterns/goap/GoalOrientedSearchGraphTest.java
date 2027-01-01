package dev.langchain4j.agentic.patterns.goap;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.junit.jupiter.api.Assertions.assertTimeoutPreemptively;

import dev.langchain4j.agentic.Agent;
import dev.langchain4j.agentic.AgenticServices;
import dev.langchain4j.agentic.planner.AgentArgument;
import dev.langchain4j.agentic.planner.AgentInstance;
import dev.langchain4j.agentic.planner.AgenticSystemTopology;
import dev.langchain4j.data.message.AiMessage;
import dev.langchain4j.model.chat.ChatModel;
import dev.langchain4j.model.chat.request.ChatRequest;
import dev.langchain4j.model.chat.response.ChatResponse;
import dev.langchain4j.service.UserMessage;
import dev.langchain4j.service.V;
import java.lang.reflect.Type;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;

class GoalOrientedSearchGraphTest {

    private static final ChatModel STUB_MODEL = new ChatModel() {
        @Override
        public ChatResponse chat(ChatRequest request) {
            return ChatResponse.builder().aiMessage(AiMessage.from("ok")).build();
        }
    };

    public interface DraftAgent {
        @Agent(description = "Creates an initial draft", outputKey = "draft")
        @UserMessage("Draft about {{topic}}")
        String draft(@V("topic") String topic);
    }

    public interface RefineAgent {
        @Agent(description = "Refines an existing draft", outputKey = "draft")
        @UserMessage("Refine {{draft}}")
        String refine(@V("draft") String draft);
    }

    public interface PublishAgent {
        @Agent(description = "Publishes a draft", outputKey = "published")
        @UserMessage("Publish {{draft}}")
        String publish(@V("draft") String draft);
    }

    public interface PublishingWorkflow {
        @Agent(description = "Publishes an article from a topic", outputKey = "published")
        @UserMessage("Publish about {{topic}}")
        String publish(@V("topic") String topic);
    }

    public interface SummaryAgent {
        @Agent(description = "Summarizes a topic", outputKey = "summary")
        @UserMessage("Summarize {{topic}}")
        String summarize(@V("topic") String topic);
    }

    public interface UnmatchedWorkflow {
        @Agent(description = "Summarizes unrelated input", outputKey = "summary")
        @UserMessage("Summarize {{unrelated}}")
        String summarize(@V("unrelated") String unrelated);
    }

    @Test
    void should_use_the_agent_whose_arguments_are_available() {
        AgentInstance byEmail = stubAgentInstance("byEmail", "customer", List.of("email"));
        AgentInstance byPhone = stubAgentInstance("byPhone", "customer", List.of("phone"));
        AgentInstance greeter = stubAgentInstance("greeter", "greeting", List.of("customer"));
        GoalOrientedSearchGraph graph = new GoalOrientedSearchGraph(List.of(byEmail, byPhone, greeter));

        assertThat(graph.search(List.of("email"), "greeting")).containsExactly(byEmail, greeter);
        assertThat(graph.search(List.of("phone"), "greeting")).containsExactly(byPhone, greeter);
        assertThat(graph.search(List.of("phone", "email"), "greeting")).containsExactly(byEmail, greeter);
        assertThat(graph.search(List.of("name"), "greeting")).isEmpty();
    }

    @Test
    void should_use_the_alternative_that_needs_fewer_agents() {
        AgentInstance a = stubAgentInstance("a", "a", List.of("start"));
        AgentInstance b = stubAgentInstance("b", "b", List.of("start"));
        AgentInstance longWay = stubAgentInstance("longWay", "goal", List.of("a", "b"));
        AgentInstance shortWay = stubAgentInstance("shortWay", "goal", List.of("b"));

        assertThat(new GoalOrientedSearchGraph(List.of(a, b, longWay, shortWay)).search(List.of("start"), "goal"))
                .containsExactly(b, shortWay);
        assertThat(new GoalOrientedSearchGraph(List.of(shortWay, longWay, b, a)).search(List.of("start"), "goal"))
                .containsExactly(b, shortWay);
    }

    @Test
    void should_invoke_an_agent_without_arguments() {
        AgentInstance clock = stubAgentInstance("clock", "date", List.of());
        AgentInstance planner = stubAgentInstance("planner", "plan", List.of("topic", "date"));
        AgentInstance unused = stubAgentInstance("unused", "other", List.of());
        GoalOrientedSearchGraph graph = new GoalOrientedSearchGraph(List.of(unused, planner, clock));

        assertThat(graph.search(List.of("topic"), "plan")).containsExactly(clock, planner);
        assertThat(graph.search(List.of(), "date")).containsExactly(clock);
    }

    @Test
    void should_use_only_the_agents_needed_for_the_goal() {
        AgentInstance b = stubAgentInstance("b", "b", List.of("a"));
        AgentInstance c = stubAgentInstance("c", "c", List.of("a"));
        AgentInstance d = stubAgentInstance("d", "d", List.of("b", "c"));
        AgentInstance goal = stubAgentInstance("goal", "goal", List.of("d"));
        AgentInstance unused = stubAgentInstance("unused", "unused", List.of("a"));
        GoalOrientedSearchGraph graph = new GoalOrientedSearchGraph(List.of(unused, goal, d, c, b));

        assertThat(graph.search(List.of("a"), "goal")).containsExactly(b, c, d, goal);
        assertThat(graph.search(List.of("a", "b"), "goal")).containsExactly(c, d, goal);
        assertThat(graph.search(List.of("a", "goal"), "goal")).isEmpty();
    }

    @Test
    void should_handle_cycles() {
        AgentInstance toFrench = stubAgentInstance("toFrench", "fr", List.of("en"));
        AgentInstance toEnglish = stubAgentInstance("toEnglish", "en", List.of("fr"));
        AgentInstance summarizer = stubAgentInstance("summarizer", "summary", List.of("fr"));
        GoalOrientedSearchGraph graph = new GoalOrientedSearchGraph(List.of(summarizer, toEnglish, toFrench));

        assertThat(graph.search(List.of("en"), "summary")).containsExactly(toFrench, summarizer);
        assertThat(graph.search(List.of("de"), "summary")).isEmpty();
    }

    @Test
    void should_handle_deep_graph_with_shared_dependencies() {
        List<AgentInstance> agents = new ArrayList<>();
        agents.add(stubAgentInstance("goal", "goal", List.of("a29", "b29")));
        for (int i = 29; i >= 0; i--) {
            List<String> arguments = i == 0 ? List.of("start") : List.of("a" + (i - 1), "b" + (i - 1));
            agents.add(stubAgentInstance("a" + i, "a" + i, arguments));
            agents.add(stubAgentInstance("b" + i, "b" + i, arguments));
        }
        GoalOrientedSearchGraph graph = new GoalOrientedSearchGraph(agents);

        List<AgentInstance> path =
                assertTimeoutPreemptively(Duration.ofSeconds(5), () -> graph.search(List.of("start"), "goal"));

        assertThat(path).hasSize(61).doesNotHaveDuplicates();
        List<String> available = new ArrayList<>(List.of("start"));
        for (AgentInstance agent : path) {
            assertThat(available)
                    .containsAll(
                            agent.arguments().stream().map(AgentArgument::name).toList());
            available.add(agent.outputKey());
        }
    }

    @Test
    void should_reach_goal_when_another_agent_refines_an_intermediate_result() {
        PublishingWorkflow workflow = AgenticServices.plannerBuilder(PublishingWorkflow.class)
                .subAgents(
                        AgenticServices.agentBuilder(RefineAgent.class)
                                .chatModel(STUB_MODEL)
                                .build(),
                        AgenticServices.agentBuilder(DraftAgent.class)
                                .chatModel(STUB_MODEL)
                                .build(),
                        AgenticServices.agentBuilder(PublishAgent.class)
                                .chatModel(STUB_MODEL)
                                .build())
                .planner(GoalOrientedPlanner::new)
                .build();

        assertThat(workflow.publish("ai")).isEqualTo("ok");
    }

    @Test
    void should_return_empty_path_for_unmatched_preconditions() {
        AgentInstance summarizer = stubAgentInstance("summarizer", "summary", List.of("topic"));
        GoalOrientedSearchGraph graph = new GoalOrientedSearchGraph(List.of(summarizer));

        assertThat(graph.search(List.of("unrelated"), "summary")).isEmpty();

        SummaryAgent summaryAgent = AgenticServices.agentBuilder(SummaryAgent.class)
                .chatModel(STUB_MODEL)
                .build();
        UnmatchedWorkflow workflow = AgenticServices.plannerBuilder(UnmatchedWorkflow.class)
                .subAgents(summaryAgent)
                .planner(GoalOrientedPlanner::new)
                .build();

        assertThatThrownBy(() -> workflow.summarize("hello"))
                .isInstanceOf(IllegalStateException.class)
                .hasMessageContaining("No path found for goal: summary");
    }

    private static AgentInstance stubAgentInstance(String name, String outputKey, List<String> argumentNames) {
        List<AgentArgument> args = argumentNames.stream()
                .map(n -> new AgentArgument(String.class, n))
                .toList();
        return new AgentInstance() {
            @Override
            public Class<?> type() {
                return Object.class;
            }

            @Override
            public Class<? extends dev.langchain4j.agentic.planner.Planner> plannerType() {
                return null;
            }

            @Override
            public String name() {
                return name;
            }

            @Override
            public String agentId() {
                return name;
            }

            @Override
            public String description() {
                return name;
            }

            @Override
            public Type outputType() {
                return String.class;
            }

            @Override
            public String outputKey() {
                return outputKey;
            }

            @Override
            public List<AgentArgument> arguments() {
                return args;
            }

            @Override
            public List<AgentInstance> subagents() {
                return List.of();
            }

            @Override
            public AgenticSystemTopology topology() {
                return AgenticSystemTopology.AI_AGENT;
            }

            @Override
            public AgentInstance parent() {
                return null;
            }

            @Override
            public boolean async() {
                return false;
            }
        };
    }
}
