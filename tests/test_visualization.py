import networkx as nx

from visualization import plot_solution_comparison


def test_plot_solution_comparison_writes_two_panel_figure(tmp_path):
    graph = nx.Graph()
    graph.add_node(0, node_type="customer", pos=(-100.0, 40.0))
    graph.add_node(1, node_type="customer", pos=(-98.0, 39.0))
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
