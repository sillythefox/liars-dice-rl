export const HINTS = {
  pg_self: "Learned by playing itself 1,000,000 times. The hardest of our agents to exploit (0.25). Bluffs on a third of its opening bids.",
  pg_mixed: "REINFORCE trained against all three bots. Close to the best possible score against each of them (0.61, 0.53, 0.62), but a player who studies it wins 0.83 per hand.",
  pg_bluffer: "REINFORCE trained only against the bluffer. Its opening bids are never bluffs, and it wins only 0.06 per hand against the honest bot.",
  mcts_model: "Tree search. Guesses your die from your bids (assuming you bluff 30% of the time), then runs 8 searches of 200 iterations.",
  mcts_uniform: "Tree search that guesses your die uniformly, ignoring what your bids say. Calls Liar too often.",
  bot_bluffer: "Scripted: bluffs 60% of the time, calls 30% of uncertain claims.",
  bot_honest: "Scripted: bluffs 5% of the time, calls 80% of uncertain claims.",
  bot_caller: "Scripted: bluffs 20% of the time, calls 95% of uncertain claims.",
  random: "Picks any legal move at random.",
};
