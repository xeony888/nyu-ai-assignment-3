import argparse
from dataclasses import dataclass
import random

@dataclass
class Config:
    non_terminal_states: int
    terminal_states: int
    actions: int
    rounds: int
    print_frequency: int
    m: int
    def __str__(self):
        return (
            f"Config(\n"
            f"  non_terminal_states={self.non_terminal_states},\n"
            f"  terminal_states={self.terminal_states},\n"
            f"  actions={self.actions},\n"
            f"  rounds={self.rounds},\n"
            f"  print_frequency={self.print_frequency},\n"
            f"  m={self.m}\n"
            f")"
        )


@dataclass
class Action:
    name: int
    cost: float
    def __hash__(self):
        return hash(self.name)
    def __eq__(self, value: "Action"):
        return self.name == value.name
    def __str__(self):
        return f"Action(name={self.name}, cost={self.cost})"
    
@dataclass
class State:
    name: int
    is_terminal: bool
    reward: float
    transition_probabilities: dict[int: dict[int: float]] # action number: dict[state number: prob]
    def __hash__(self):
        return hash(self.name)
    def __eq__(self, value: "State"):
        return self.name == value.name
    def __str__(self):
        transitions_str = {}
        for action, dests in self.transition_probabilities.items():
            transitions_str[action.name] = {s.name: p for s, p in dests.items()}
        return (
            f"State(name={self.name}, "
            f"is_terminal={self.is_terminal}, "
            f"reward={self.reward}, "
            f"transitions={transitions_str})"
        )
    
@dataclass(frozen=True)
class Index:
    state: int
    action: int
    def __str__(self):
        return f"Index: state={self.state}, action={self.action}"
    def __hash__(self):
        return hash((self.state, self.action))

def choose_action(s: State, smallest_terminal_reward: float, largest_terminal_reward: float, total_times_been_at_state: int, count: dict[Index, int], total: dict[Index, int], M: int) -> int: # returns int of action
    n = len(s.transition_probabilities)
    for key in count.keys():
        if key.state == s.name and count[key] == 0:
            return key.action
    avg: list[float] = []
    for i in range(n):
        index = Index(state=s.name, action=i)
        avg.append(total[index]/count[index])
    bottom = min(min(avg), smallest_terminal_reward)
    top = largest_terminal_reward

    savg: list[float] = []
    for i in range(n):
        amount: float = 0.25 + 0.75 * ((avg[i] - bottom) / (top - bottom))
        savg.append(amount)
    c = total_times_been_at_state
    up: list[float] = []
    for i in range(n):
        amount: float = savg[i] ** (c/M)
        up.append(amount)
    norm = sum(up)
    p: list[float] = []
    for i in range(n):
        amount = up[i] / norm
        p.append(amount)
    chosen_index = random.choices(range(n), weights=p, k=1)[0]
    return chosen_index

    
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("filename", help="path to the file to be read")
    args = parser.parse_args()
    with open(args.filename, "r") as f:
        contents = f.read()
    config, states, actions = parse_parameters(contents)
    print(config, states, actions)
    count, total = learn(config, states, actions)
def print_update(i: int, count: dict[Index, int], total: dict[Index, float], individual_states: list[State], individual_actions: list[Action], ):
    print("\n===== Round", i, "=====")
    print("Count:")
    for s in individual_states:
        row = []
        for a in individual_actions:
            idx = Index(state=s.name, action=a.name)
            row.append(str(count[idx]))
        print(f"State {s.name}: " + " ".join(row))
    print("\nTotal:")
    for s in individual_states:
        row = []
        for a in individual_actions:
            idx = Index(state=s.name, action=a.name)
            row.append(f"{total[idx]:.3f}")
        print(f"State {s.name}: " + " ".join(row))
    print("\nBest Moves:")
    for s in individual_states:
        best_action = None
        best_value = float("-inf")
        unknown = False
        for a in individual_actions:
            idx = Index(state=s.name, action=a.name)
            if count[idx] == 0:
                unknown = True
                break
            value = total[idx] / count[idx]
            if value > best_value:
                best_value = value
                best_action = a.name
        if unknown:
            print(f"State {s.name}: U")
        else:
            print(f"State {s.name}: {best_action}")
    print("==============================\n")

def learn(config: Config, states: dict[int, State], actions: dict[int, Action]) -> tuple[dict[Index, int],dict[Index, float]]:
    individual_states: list[State] = states.values()
    individual_actions: list[Action] = actions.values()
    count: dict[Index, int] = {}
    total: dict[Index, float] = {}
    for state in individual_states:
        for action in individual_actions:
            index = Index(state=state.name, action=action.name)
            count[index] = 0
            total[index] = 0.0

    terminal_rewards = [s.reward for s in individual_states if s.is_terminal]
    smallest_terminal_reward = min(terminal_rewards)
    largest_terminal_reward = max(terminal_rewards)
    for i in range(config.rounds):
        non_terminal_states = [s for s in individual_states if not s.is_terminal]
        current_state = random.choice(non_terminal_states)      
        path: list[Index] = []
        state_visit_count: dict[int, int] = {s.name: 0 for s in individual_states} 
        if config.print_frequency != 0 and i % config.print_frequency == 0:
            print_update(i, count, total, individual_states, individual_actions)
        while not current_state.is_terminal:
            action_index = choose_action(
                s=current_state,
                smallest_terminal_reward=smallest_terminal_reward,
                largest_terminal_reward=largest_terminal_reward,
                total_times_been_at_state=state_visit_count[current_state.name],
                count=count,
                total=total,
                M=config.m
            )

            idx = Index(state=current_state.name, action=action_index)
            path.append(idx)

            transitions = current_state.transition_probabilities[action_index]
            next_state_name = random.choices(
                list(transitions.keys()),
                weights=list(transitions.values()),
                k=1
            )[0]

            next_state = states[next_state_name]

            state_visit_count[current_state.name] += 1

            current_state = next_state

        terminal_reward = current_state.reward

        for idx in path:
            count[idx] += 1
            total[idx] += terminal_reward

    return count, total

def parse_parameters(contents: str) -> tuple[Config, dict[int, State], dict[int, Action]]:
    lines = contents.splitlines()
    config_params = lines[0].strip().split(" ")
    config = Config(
        non_terminal_states=int(config_params[0]),
        terminal_states=int(config_params[1]),
        actions=int(config_params[2]),
        rounds=int(config_params[3]),
        print_frequency=int(config_params[4]),
        m=int(config_params[5])
    )

    states: dict[int, State] = {}
    for i in range(0, config.non_terminal_states):
        states[i] = State(name=i, transition_probabilities={}, is_terminal=False, reward=0)
    for i in range(0, config.terminal_states):
        name = i + config.non_terminal_states
        states[name] = State(name=name, transition_probabilities={}, is_terminal=True, reward=0)

    reward_params = lines[1].strip().split(" ")
    reward_params_pairs = [reward_params[i:i+2] for i in range(0, len(reward_params), 2)]
    for pair in reward_params_pairs:
        states[int(pair[0])].reward = float(pair[1])
    
    actions: dict[int, Action] = {}
    for i in range(0, config.actions):
        actions[i] = Action(name=i, cost=0)

    cost_params = lines[2].strip().split(" ")
    cost_params_pairs = [cost_params[i:i+2] for i in range(0, len(cost_params), 2)]
    for pair in cost_params_pairs:
        actions[int(pair[0])].cost = float(pair[1])
    for i in range(3, len(lines)):
        line = lines[i].strip().split(" ")
        if len(line) == 0:
            continue
        print("Line: " + str(line))
        [state, action] = [int(item) for item in line[0].strip().split(":")]
        movement_params_pairs = [line[i:i+2] for i in range(1, len(line), 2)]
        for pair in movement_params_pairs:
            [destination, probability] = [float(item) for item in pair]    
            states[state].transition_probabilities.setdefault(action, {})[destination] = probability

    return config, states, actions




if __name__ == "__main__":
    main()