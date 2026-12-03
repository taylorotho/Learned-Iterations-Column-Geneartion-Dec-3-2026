#Note that we make edges in the customer graph between each node. That means many nodes are across the county
# Those cross country nodes are very unlikely to be used. We can signfiicantly reduce the number of routes
#coming from dynamic programming if we limit these cross country routes using max_distance. For now
max_distance = 100000000000000
