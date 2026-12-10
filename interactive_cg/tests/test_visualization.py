import networkx as nx

from visualization import plot_solution_comparison


def test_plot_solution_comparison_writes_two_panel_figure(tmp_path):
    graph = nx.Graph()
    graph.add_node(0, node_type="customer", demand=12, pos=(-100.0, 40.0))
    graph.add_node(1, node_type="customer", demand=34, pos=(-98.0, 39.0))
    graph.add_node(100, node_type="depot", name="Test depot", pos=(-99.0, 38.0))
    graph.add_edge(100, 0, weight=2.0)
    graph.add_edge(0, 1, weight=3.0)
    graph.add_edge(1, 100, weight=4.0)
    routes = ((100, 0, 1, 100),)
    output = tmp_path / "comparison.png"

    figure = plot_solution_comparison(
        graph,
        routes,
        routes,
        save_path=output,
    )

    assert output.is_file()
    assert output.stat().st_size > 0
    assert len(figure.axes) == 2
    assert figure.axes[0].get_title().startswith("Greedy solution")
    assert figure.axes[1].get_title().startswith("Restricted integer solution")
    assert [text.get_text() for text in figure.axes[0].texts] == ["12", "34"]


def test_plot_solution_comparison_uses_a_separate_color_for_each_truck(tmp_path):
    graph = nx.Graph()
    graph.add_node(0, node_type="customer", demand=12, pos=(-100.0, 40.0))
    graph.add_node(1, node_type="customer", demand=34, pos=(-98.0, 39.0))
    graph.add_node(100, node_type="depot", name="Test depot", pos=(-99.0, 38.0))
    graph.add_edge(100, 0, weight=2.0)
    graph.add_edge(100, 1, weight=3.0)
    routes = ((100, 0, 100), (100, 1, 100))

    figure = plot_solution_comparison(
        graph,
        routes,
        routes,
        save_path=tmp_path / "truck-colors.png",
        blend_colors_by_depot=False,
    )

    greedy_colors = [line.get_color() for line in figure.axes[0].lines]
    selected_colors = [line.get_color() for line in figure.axes[1].lines]
    assert greedy_colors[0] != greedy_colors[1]
    assert selected_colors == greedy_colors


def test_demand_labels_can_be_turned_off(tmp_path):
    graph = nx.Graph()
    graph.add_node(0, node_type="customer", demand=12, pos=(-100.0, 40.0))
    graph.add_node(100, node_type="depot", name="Test depot", pos=(-99.0, 38.0))
    graph.add_edge(100, 0, weight=2.0)
    routes = ((100, 0, 100),)

    figure = plot_solution_comparison(
        graph,
        routes,
        routes,
        save_path=tmp_path / "no-demands.png",
        show_demands=False,
    )

    assert len(figure.axes[0].texts) == 0
    assert len(figure.axes[1].texts) == 0


def test_large_route_count_uses_a_compact_colorbar(tmp_path):
    graph = nx.Graph()
    graph.add_node(0, node_type="customer", demand=12, pos=(-100.0, 40.0))
    graph.add_node(100, node_type="depot", name="Test depot", pos=(-99.0, 38.0))
    graph.add_edge(100, 0, weight=2.0)
    routes = tuple((100, 0, 100) for _ in range(21))

    figure = plot_solution_comparison(
        graph,
        routes,
        routes,
        save_path=tmp_path / "compact-colorbar.png",
        blend_colors_by_depot=False,
    )

    assert len(figure.axes) == 3
    assert figure.axes[2].get_xlabel() == "Truck / route number"
    assert figure.legends == []


def test_route_colors_can_be_blended_by_home_depot(tmp_path):
    graph = nx.Graph()
    graph.add_node(0, node_type="customer", demand=12, pos=(-100.0, 40.0))
    graph.add_node(1, node_type="customer", demand=12, pos=(-90.0, 40.0))
    graph.add_node(100, node_type="depot", name="West depot", pos=(-101.0, 38.0))
    graph.add_node(101, node_type="depot", name="East depot", pos=(-89.0, 38.0))
    graph.add_edge(100, 0, weight=2.0)
    graph.add_edge(101, 1, weight=2.0)
    routes = ((100, 0, 100), (101, 1, 101))

    figure = plot_solution_comparison(
        graph, routes, routes,
        save_path=tmp_path / "depot-blend.png",
        blend_colors_by_depot=True,
    )

    assert figure.axes[0].lines[0].get_color() != figure.axes[0].lines[1].get_color()
    assert figure.axes[0].lines[0].get_color() == figure.axes[1].lines[0].get_color()
    assert figure.legends[0].get_title().get_text() == "Depot color family"
    assert [text.get_text() for text in figure.legends[0].get_texts()] == [
        "West depot", "East depot",
    ]
