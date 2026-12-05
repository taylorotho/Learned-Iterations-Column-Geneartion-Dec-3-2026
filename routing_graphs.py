customer_count = 1000
depot_count = 5 #depots do not need to be inputted in the milp. The only thing we really need to input to the MILP are the routes, a_ir, c_r, and K
number_of_trucks = 350
truck_capacity = 206 #based on Hexaly's model.
# Optional resource bound for dynamic-programming route pricing.
greedy_max_distance = 50.0  # relaxed limit for initial greedy routes
max_distance = 50.0 #average is 19.9, max is 56, min is 0
# Use one exact route color per home depot in route plots.
blend_route_colors_by_depot = True
