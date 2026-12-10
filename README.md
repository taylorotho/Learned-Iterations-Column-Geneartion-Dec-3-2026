# Learned-Iterations-Column-Geneartion-Dec-3-2026
This is an RL assisted column generation. The monte carlo methods learns how many variables to add to each iteration of column generation. This is dependent on the stabilization of the dual prices, compute time for the pricing problem, etc.

Here's a list of all the files:
find my plan in latex_and_documentation
hexaly_list_variables.txt is just interest personally. Hexally has a really cool solver
routing_graphs creates teh graphs for a specific example of thsi problem. Adjustable for N, K, and number of depots.
col_gen_cutting_stock is where the cg comes into one place.
colgen-cuting_stock.ipynb is what I first started off with.

I found this link after starting dynamic programming. I think it is helpful and I may reference it for a starting foundation for code from time to time. 
https://github.com/Guard42/A-Branch-and-Price-Algorithm-for-VRPTW/tree/main/bpvrptw

Some important and interesting results
Adding more variables to the RMP makes the pricing take longer. Less dominance. This is important
Restricting possible routes to local neighborhoods speeds things up.
The “best 500” policy aggravates the degeneracy. The most-negative routes
  commonly:

  - Cover the same high-dual customers.
  - Overlap heavily with one another.
  - Lack complementary routes needed to preserve exact coverage.
  - Differ only slightly in customer composition or depot.

  I use >= rather than ==  for Σ ax = 1. I believe it is more accurate to an actual scenario.


  Possible states to add: how many columns had negative reduced price. If zero, then maybe increase the label amount. 
  Principle: avoid RL where deterministic methods work. 
  Principle: try to model the RL to be something that can be flexible to all things:
  Principle: don't make the RL too complex.

  Implement dual values next time. We'll keep instances small so the RL can train quickly. We can vary it over 50, 100, 150, 200