customer_count = 100
depot_count = 5 #depots do not need to be inputted in the milp. The only thing we really need to input to the MILP are the routes, a_ir, c_r, and K
number_of_trucks = 35
truck_capacity = 206 #based on Hexaly's model.
# Optional resource bound for dynamic-programming route pricing.
max_distance = 50.0 #average is 19.9, max is 56, min is 0
