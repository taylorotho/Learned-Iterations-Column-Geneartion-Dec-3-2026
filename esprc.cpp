// Elementary shortest-path pricing with resource constraints (ESPPRC).
//
// Node indices 0..customer_count-1 are customers; the remaining nodes are
// depots. Input is whitespace-delimited:
//   customer_count depot_count arc_count
//   capacity fleet_dual reduced_cost_threshold max_routes max_labels
//   time_limit_seconds max_route_distance verbose progress_interval
//   <customer demands>
//   <customer dual prices>
//   arc_count lines: from to travel_cost
// Use -1 for no time limit. Each directed travel arc must be supplied.
// Output begins with a SUMMARY line followed by zero or more ROUTE lines.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

constexpr double kEpsilon = 1e-9;

struct Label {
    int depot;
    int node;
    long long parent;
    std::vector<std::uint64_t> visited;
    double load;
    double distance;
    double reduced_cost;
    bool active = true;
};

struct QueueEntry {
    double reduced_cost;
    double distance;
    double load;
    std::uint64_t insertion_order;
    std::size_t label_index;
};

struct QueueLater {
    bool operator()(const QueueEntry& left, const QueueEntry& right) const {
        return std::tie(left.reduced_cost, left.distance, left.load,
                        left.insertion_order, left.label_index) >
               std::tie(right.reduced_cost, right.distance, right.load,
                        right.insertion_order, right.label_index);
    }
};

struct Terminal {
    double reduced_cost;
    double true_cost;
    std::size_t label_index;
};

std::vector<std::size_t> select_spread_indices(
    const std::vector<Terminal>& ranked, std::size_t selection_count) {
    selection_count = std::min(selection_count, ranked.size());
    std::vector<std::size_t> selected;
    selected.reserve(selection_count);
    if (selection_count == 0) return selected;

    if (selection_count == ranked.size()) {
        for (std::size_t index = 0; index < ranked.size(); ++index) {
            selected.push_back(index);
        }
        return selected;
    }

    std::vector<bool> used(ranked.size(), false);
    const double minimum_reduced_cost = ranked.front().reduced_cost;
    for (std::size_t target_index = 0; target_index < selection_count;
         ++target_index) {
        const double fraction =
            selection_count == 1
                ? 0.0
                : static_cast<double>(target_index) /
                      static_cast<double>(selection_count - 1);
        const double target =
            minimum_reduced_cost + (0.0 - minimum_reduced_cost) * fraction;
        const auto boundary = std::lower_bound(
            ranked.begin(), ranked.end(), target,
            [](const Terminal& terminal, double value) {
                return terminal.reduced_cost < value;
            });
        const std::size_t insertion = static_cast<std::size_t>(
            std::distance(ranked.begin(), boundary));

        std::ptrdiff_t left = static_cast<std::ptrdiff_t>(insertion) - 1;
        while (left >= 0 && used[static_cast<std::size_t>(left)]) --left;
        std::size_t right = insertion;
        while (right < ranked.size() && used[right]) ++right;

        std::size_t chosen;
        if (left < 0) {
            chosen = right;
        } else if (right == ranked.size()) {
            chosen = static_cast<std::size_t>(left);
        } else {
            const std::size_t left_index = static_cast<std::size_t>(left);
            const double left_distance =
                std::abs(ranked[left_index].reduced_cost - target);
            const double right_distance =
                std::abs(ranked[right].reduced_cost - target);
            // Prefer the more-negative route when distances are equal.
            chosen = left_distance <= right_distance ? left_index : right;
        }
        used[chosen] = true;
        selected.push_back(chosen);
    }
    return selected;
}

bool is_subset(const std::vector<std::uint64_t>& left,
               const std::vector<std::uint64_t>& right) {
    for (std::size_t word = 0; word < left.size(); ++word) {
        if ((left[word] & right[word]) != left[word]) return false;
    }
    return true;
}

bool dominates(const Label& left, const Label& right, std::size_t left_index,
               std::size_t right_index) {
    if (left.depot != right.depot || left.node != right.node ||
        !is_subset(left.visited, right.visited)) {
        return false;
    }
    const bool weak =
        left.reduced_cost <= right.reduced_cost + kEpsilon &&
        left.load <= right.load + kEpsilon &&
        left.distance <= right.distance + kEpsilon;
    const bool strict =
        left.reduced_cost < right.reduced_cost - kEpsilon ||
        left.load < right.load - kEpsilon ||
        left.distance < right.distance - kEpsilon ||
        left.visited != right.visited;
    return weak && (strict || left_index < right_index);
}

std::string terminal_key(int depot,
                         const std::vector<std::uint64_t>& visited) {
    std::string key(reinterpret_cast<const char*>(&depot), sizeof(depot));
    key.append(reinterpret_cast<const char*>(visited.data()),
               visited.size() * sizeof(visited[0]));
    return key;
}

double seconds_since(
    const std::chrono::steady_clock::time_point& start_time) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start_time)
        .count();
}

std::string format_count(std::size_t value) {
    std::string result = std::to_string(value);
    for (std::ptrdiff_t position =
             static_cast<std::ptrdiff_t>(result.size()) - 3;
         position > 0; position -= 3) {
        result.insert(static_cast<std::size_t>(position), ",");
    }
    return result;
}

std::string format_scalar(double value) {
    std::ostringstream output;
    output << std::setprecision(12) << value;
    return output.str();
}

int solve() {
    const auto start_time = std::chrono::steady_clock::now();

    int customer_count;
    int depot_count;
    long long arc_count;
    double capacity;
    double fleet_dual;
    double reduced_cost_threshold;
    long long max_routes;
    long long max_labels;
    double time_limit_seconds;
    double max_route_distance;
    int verbose;
    long long progress_interval;
    if (!(std::cin >> customer_count >> depot_count >> arc_count >> capacity >>
          fleet_dual >> reduced_cost_threshold >> max_routes >> max_labels >>
          time_limit_seconds >> max_route_distance >> verbose >>
          progress_interval)) {
        throw std::runtime_error("invalid input header");
    }
    if (customer_count <= 0 || depot_count <= 0 || arc_count < 0 ||
        !std::isfinite(capacity) || capacity < 0 ||
        !std::isfinite(fleet_dual) || max_routes < 0 || max_labels < 1 ||
        time_limit_seconds < -1 || max_route_distance < 0 ||
        progress_interval < 1) {
        throw std::runtime_error("invalid dimensions, resources, or limits");
    }

    const int node_count = customer_count + depot_count;
    std::vector<double> demands(customer_count);
    std::vector<double> duals(customer_count);
    for (double& demand : demands) {
        if (!(std::cin >> demand) || !std::isfinite(demand) || demand < 0) {
            throw std::runtime_error("invalid customer demand");
        }
    }
    for (double& dual : duals) {
        if (!(std::cin >> dual) || !std::isfinite(dual)) {
            throw std::runtime_error("invalid customer dual");
        }
    }

    const double missing = std::numeric_limits<double>::quiet_NaN();
    std::vector<std::vector<double>> costs(
        node_count, std::vector<double>(node_count, missing));
    for (long long arc = 0; arc < arc_count; ++arc) {
        int from;
        int to;
        double cost;
        if (!(std::cin >> from >> to >> cost) || from < 0 ||
            from >= node_count || to < 0 || to >= node_count ||
            !std::isfinite(cost) || cost < 0) {
            throw std::runtime_error("invalid travel arc");
        }
        costs[from][to] = cost;
    }

    const std::size_t mask_words =
        (static_cast<std::size_t>(customer_count) + 63) / 64;
    std::vector<Label> labels;
    labels.reserve(static_cast<std::size_t>(
        std::min<long long>(max_labels, 1'000'000)));
    std::unordered_map<long long, std::vector<std::size_t>> buckets;
    std::priority_queue<QueueEntry, std::vector<QueueEntry>, QueueLater> queue;
    std::unordered_map<std::string, Terminal> terminals;
    std::uint64_t insertion_order = 0;
    long long dominated_count = 0;
    long long next_progress_report = progress_interval;

    auto log = [&](const std::string& message) {
        if (!verbose) return;
        std::cerr << "[Routing " << std::fixed << std::setw(8)
                  << std::setprecision(2) << seconds_since(start_time)
                  << "s] " << message << '\n' << std::flush;
    };

    log("Starting ESPPRC pricing with " + std::to_string(customer_count) +
        " customers, " + std::to_string(depot_count) +
        " depots, capacity=" + format_scalar(capacity) +
        ", label_limit=" +
        format_count(static_cast<std::size_t>(max_labels)) + ".");

    auto add_label = [&](Label candidate) -> long long {
        const long long bucket_key =
            static_cast<long long>(candidate.depot) * node_count +
            candidate.node;
        auto& bucket = buckets[bucket_key];
        const std::size_t new_index = labels.size();

        for (std::size_t old_index : bucket) {
            if (labels[old_index].active &&
                dominates(labels[old_index], candidate, old_index,
                          new_index)) {
                ++dominated_count;
                return -1;
            }
        }

        std::vector<std::size_t> kept;
        kept.reserve(bucket.size() + 1);
        for (std::size_t old_index : bucket) {
            Label& old = labels[old_index];
            if (!old.active) continue;
            if (dominates(candidate, old, new_index, old_index)) {
                old.active = false;
                ++dominated_count;
            } else {
                kept.push_back(old_index);
            }
        }

        labels.push_back(std::move(candidate));
        kept.push_back(new_index);
        bucket = std::move(kept);
        const Label& added = labels[new_index];
        queue.push({added.reduced_cost, added.distance, added.load,
                    insertion_order++, new_index});
        if (verbose &&
            static_cast<long long>(labels.size()) >= next_progress_report) {
            log("Created " + format_count(labels.size()) +
                " labels; queue=" + format_count(queue.size()) +
                "; dominated/pruned=" +
                format_count(static_cast<std::size_t>(dominated_count)) +
                "; improving route sets=" +
                format_count(terminals.size()) + ".");
            while (next_progress_report <=
                   static_cast<long long>(labels.size())) {
                next_progress_report += progress_interval;
            }
        }
        return static_cast<long long>(new_index);
    };

    bool exhausted = true;
    log("Seeding one initial label per depot...");
    for (int depot = customer_count; depot < node_count; ++depot) {
        if (static_cast<long long>(labels.size()) >= max_labels) {
            exhausted = false;
            break;
        }
        add_label({depot, depot, -1,
                   std::vector<std::uint64_t>(mask_words), 0.0, 0.0,
                   -fleet_dual, true});
    }

    bool stop = false;
    while (!queue.empty() && !stop) {
        if (time_limit_seconds >= 0 &&
            seconds_since(start_time) >= time_limit_seconds) {
            exhausted = false;
            break;
        }
        const std::size_t label_index = queue.top().label_index;
        queue.pop();
        if (!labels[label_index].active) continue;

        // Adding a child can reallocate labels, so expand a value copy.
        const Label label = labels[label_index];
        for (int customer = 0; customer < customer_count; ++customer) {
            const std::size_t word = static_cast<std::size_t>(customer) / 64;
            const std::uint64_t bit =
                std::uint64_t{1} << (static_cast<unsigned>(customer) % 64);
            if (label.visited[word] & bit) continue;

            const double load = label.load + demands[customer];
            if (load > capacity + kEpsilon) continue;
            const double outward = costs[label.node][customer];
            const double home = costs[customer][label.depot];
            if (std::isnan(outward) || std::isnan(home)) continue;
            const double distance = label.distance + outward;
            if (distance + home > max_route_distance + kEpsilon) continue;

            if (static_cast<long long>(labels.size()) >= max_labels) {
                exhausted = false;
                stop = true;
                break;
            }
            Label child{label.depot,
                        customer,
                        static_cast<long long>(label_index),
                        label.visited,
                        load,
                        distance,
                        label.reduced_cost + outward - duals[customer],
                        true};
            child.visited[word] |= bit;
            const long long child_index = add_label(std::move(child));
            if (child_index < 0) continue;

            const Label& added = labels[static_cast<std::size_t>(child_index)];
            const double true_cost = distance + home;
            const double route_reduced_cost = added.reduced_cost + home;
            if (route_reduced_cost < reduced_cost_threshold - kEpsilon) {
                const std::string key =
                    terminal_key(added.depot, added.visited);
                const Terminal candidate{route_reduced_cost, true_cost,
                                         static_cast<std::size_t>(child_index)};
                auto existing = terminals.find(key);
                if (existing == terminals.end() ||
                    std::tie(candidate.reduced_cost, candidate.true_cost) <
                        std::tie(existing->second.reduced_cost,
                                 existing->second.true_cost)) {
                    terminals[key] = candidate;
                }
            }
        }
    }

    if (exhausted) {
        log("Label queue exhausted; pricing search is complete.");
    } else if (time_limit_seconds >= 0 &&
               seconds_since(start_time) >= time_limit_seconds) {
        log("Search stopped at the time limit before exhausting the label queue.");
    } else {
        log("Search stopped at the label limit before exhausting the label queue.");
    }

    std::vector<Terminal> ranked;
    ranked.reserve(terminals.size());
    for (const auto& item : terminals) ranked.push_back(item.second);
    std::sort(ranked.begin(), ranked.end(),
              [](const Terminal& left, const Terminal& right) {
                  return std::tie(left.reduced_cost, left.true_cost,
                                  left.label_index) <
                         std::tie(right.reduced_cost, right.true_cost,
                                  right.label_index);
              });
    const std::vector<std::size_t> selected_indices =
        select_spread_indices(ranked, static_cast<std::size_t>(max_routes));
    const std::size_t returned = selected_indices.size();

    log("Pricing summary: created=" + format_count(labels.size()) +
        ", dominated/pruned=" +
        format_count(static_cast<std::size_t>(dominated_count)) +
        ", negative route sets=" + format_count(ranked.size()) +
        ", returned=" + format_count(returned) + ".");

    std::cout << std::setprecision(17);
    std::cout << "SUMMARY " << (exhausted ? 1 : 0) << ' ' << labels.size()
              << ' ' << dominated_count << ' ' << seconds_since(start_time)
              << ' ' << ranked.size() << ' ' << returned << '\n';
    for (std::size_t route = 0; route < returned; ++route) {
        const Terminal& terminal = ranked[selected_indices[route]];
        std::vector<int> customers;
        long long walk = static_cast<long long>(terminal.label_index);
        while (walk >= 0) {
            const Label& current = labels[static_cast<std::size_t>(walk)];
            if (current.node != current.depot) {
                customers.push_back(current.node);
            }
            walk = current.parent;
        }
        std::reverse(customers.begin(), customers.end());
        const Label& last = labels[terminal.label_index];
        std::cout << "ROUTE " << terminal.reduced_cost << ' '
                  << terminal.true_cost << ' ' << last.depot << ' '
                  << last.load << ' ' << customers.size();
        for (int customer : customers) std::cout << ' ' << customer;
        std::cout << '\n';
    }
    return 0;
}

}  // namespace

int main() {
    try {
        return solve();
    } catch (const std::exception& error) {
        std::cerr << "ESPPRC error: " << error.what() << '\n';
        return 2;
    }
}
