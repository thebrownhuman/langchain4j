package dev.langchain4j.agentic.patterns.goap;

import static dev.langchain4j.internal.Utils.isNullOrBlank;

import dev.langchain4j.agentic.planner.AgentArgument;
import dev.langchain4j.agentic.planner.AgentInstance;
import java.util.Collection;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class GoalOrientedSearchGraph {

    private static final Logger LOG = LoggerFactory.getLogger(GoalOrientedSearchGraph.class);

    private final List<AgentInstance> agents;

    public GoalOrientedSearchGraph(List<AgentInstance> agents) {
        this.agents = agents.stream()
                .filter(agent -> !isNullOrBlank(agent.outputKey()))
                .toList();
    }

    /**
     * Searches the agents that lead from the available keys to the goal.
     * An agent can be invoked when all its arguments are available. When more agents produce the same key,
     * only one of them is part of the result: the one that needs fewer agents.
     *
     * @param preconditions the keys that are already available
     * @param goal          the key to produce
     * @return the agents in the order in which they have to be invoked, or an empty list if the goal can't be
     *         reached, or is already available
     */
    public List<AgentInstance> search(Collection<String> preconditions, String goal) {
        // for each key that can be produced, all the agents that are needed for it, and the one that produces it
        Map<String, Set<AgentInstance>> agentsByKey = new HashMap<>();
        Map<String, AgentInstance> producers = new HashMap<>();
        preconditions.forEach(key -> agentsByKey.put(key, Set.of()));

        boolean changed = true;
        while (changed) {
            changed = false;
            for (AgentInstance agent : agents) {
                Set<AgentInstance> neededAgents = neededAgents(agent, agentsByKey);
                if (neededAgents == null) {
                    continue;
                }
                Set<AgentInstance> currentAgents = agentsByKey.get(agent.outputKey());
                if (currentAgents == null || neededAgents.size() < currentAgents.size()) {
                    agentsByKey.put(agent.outputKey(), neededAgents);
                    producers.put(agent.outputKey(), agent);
                    changed = true;
                }
            }
        }

        Set<AgentInstance> agentsPath = new LinkedHashSet<>();
        addAgentsToProduce(goal, producers, agentsPath);
        LOG.info(
                "Agents path sequence: {}",
                agentsPath.stream().map(AgentInstance::name).toList());
        return List.copyOf(agentsPath);
    }

    /**
     * @return the given agent and all the agents that are needed for its arguments, or null if one of its arguments
     *         can't be produced (yet)
     */
    private static Set<AgentInstance> neededAgents(AgentInstance agent, Map<String, Set<AgentInstance>> agentsByKey) {
        Set<AgentInstance> neededAgents = new HashSet<>();
        for (AgentArgument argument : agent.arguments()) {
            Set<AgentInstance> argumentAgents = agentsByKey.get(argument.name());
            if (argumentAgents == null) {
                return null;
            }
            neededAgents.addAll(argumentAgents);
        }
        neededAgents.add(agent);
        return neededAgents;
    }

    private static void addAgentsToProduce(
            String key, Map<String, AgentInstance> producers, Set<AgentInstance> agentsPath) {
        AgentInstance producer = producers.get(key);
        if (producer == null || agentsPath.contains(producer)) {
            return;
        }
        producer.arguments().forEach(argument -> addAgentsToProduce(argument.name(), producers, agentsPath));
        agentsPath.add(producer);
    }
}
