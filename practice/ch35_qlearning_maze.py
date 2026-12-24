# -*- coding: utf-8 -*-
"""practice/ch35_qlearning_maze.py — Chapter 35: Q-learning in the hallway.

Run:  python ch35_qlearning_maze.py           (the chapter's hallway)
      python ch35_qlearning_maze.py --trap  (with a penalty in cell B)
Requirements: standard library only.

What you practice:
  1. The chapter's 4-cell hallway, with the real update equation
     (here the variant that costs -1 per step, instead of paying +10 on arrival).
  2. The effect of gamma: lower it from 0.9 to 0.1 and the agent turns nearsighted.
  3. How a penalty (-10) changes the policy without changing the goal.

Break something: set alpha to 0.05 and see how many episodes it takes
to settle down.
"""

import random

random.seed(11)

STEP_COST = -1.0        # cost of moving
GOAL_COST = 0.0         # reaching the goal costs nothing
TRAP_B = 0.0            # optional penalty in cell B (1 = with --trap)

def episode(Q, alpha, gamma, start, goal=3, n_cells=4, epsilon=0.2, max_steps=50):
    s = start
    for _ in range(max_steps):
        # epsilon-greedy over the two actions: 0 = go left, 1 = go right
        if random.random() < epsilon:
            a = random.choice((0, 1))
        else:
            a = max((0, 1), key=lambda k: Q[s][k])
        s2 = min(n_cells - 1, max(0, s + (1 if a else -1)))
        if s2 == goal:
            r, done = GOAL_COST, True
        elif s2 == 1 and TRAP_B:
            r, done = -10.0, False
        else:
            r, done = STEP_COST, False
        future = 0.0 if done else max(Q[s2])
        Q[s][a] += alpha * (r + gamma * future - Q[s][a])
        if done:
            return 1
        s = s2
    return 0

def main():
    import sys
    global TRAP_B
    if "--trap" in sys.argv:
        TRAP_B = 1

    for gamma in (0.9, 0.1):
        Q = [[0.0, 0.0] for _ in range(4)]
        successes = 0
        for _ in range(200):
            successes += episode(Q, alpha=0.5, gamma=gamma, start=0)
        print("=" * 62)
        print(f"Q-learning in the hallway | gamma = {gamma} | "
              f"trap in B: {'YES' if TRAP_B else 'no'} | goal reached: {successes}/200")
        print("=" * 62)
        print("     cell:         A        B        C        GOAL")
        for action, name in ((0, "left"), (1, "right")):
            values = [f"{Q[i][action]:7.2f}" for i in range(4)]
            print(f"  Q_{name:<9} {''.join(values)}")
        policy = ["<- or ->" if abs(Q[i][1] - Q[i][0]) < 1e-9
                  else ("->" if Q[i][1] > Q[i][0] else "<-") for i in range(4)]
        print(f"  greedy policy:  {policy}")
        print()

    print("Reading: with gamma = 0.9 the agent sees the goal 'from far away'")
    print("(values grow toward the goal); with gamma = 0.1 it is nearsighted and")
    print("only reacts to the immediate reward. Gamma decides")
    print("how much the future weighs in each cell.")

if __name__ == "__main__":
    main()
