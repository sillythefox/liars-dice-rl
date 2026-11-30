// One line about each agent, with numbers from results/baseline.json and the experiments.
export const HINTS = {
  pg_self: "Learned by playing itself 1,000,000 times. The hardest of our agents to exploit (0.25). Bluffs on a third of its opening bids.",
  q_self: "Learned by playing itself. Always picks its highest-valued move, so for a given die it either always bluffs or never does.",
  q_mixed: "Trained against all three bots. Close to the best possible score against each of them, but a player who studies it wins 0.78 per hand.",
  q_bluffer: "Trained only against the bluffer bot, which it beats by 0.67 per hand (0.68 is the most anyone can get).",
  pg_bluffer: "REINFORCE trained against the bluffer. Its opening bids are almost never bluffs, and it wins only 0.06 per hand against the honest bot.",
  mcts_model: "Tree search. Guesses your die from your bids (assuming you bluff 30% of the time), then runs 8 searches of 200 iterations.",
  mcts_uniform: "Tree search that guesses your die uniformly, ignoring what your bids say. Calls Liar too often.",
  bot_bluffer: "Scripted: bluffs 60% of the time, calls 30% of uncertain claims.",
  bot_honest: "Scripted: bluffs 5% of the time, calls 80% of uncertain claims.",
  bot_caller: "Scripted: bluffs 20% of the time, calls 95% of uncertain claims.",
  random: "Picks any legal move at random.",
};
