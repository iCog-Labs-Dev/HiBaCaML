"""MNIST shell editing in logical tier order, with fixed physical model coordinates."""

import jax
import jax.numpy as jnp
import numpy as np

from hibacaml.control.roles import REGIONS, initial_roles, physical_labels
from hibacaml.control.shells import ShellController


@jax.jit
def _ordered_node(node, order):
    """Gather only the three unit fields read or written by the shell editor."""
    weights, biases = dict(node.weights), dict(node.biases)
    for fields, prefix in ((weights, ""), (biases, "b_"), (biases, "log_precision_")):
        keys = [prefix + region for region in REGIONS]
        joined = jnp.concatenate([fields[key] for key in keys], axis=-1)[..., order]
        start = 0
        for key in keys:
            end = start + fields[key].shape[-1]
            fields[key] = joined[..., start:end]
            start = end
    return node._replace(weights=weights, biases=biases)


class RoleShellController(ShellController):
    """Use the MNIST scores and schedule for all four roles, including the kernel.

    The ordered views exist only for the editor. The graph, recurrent wiring and
    optimizer always see the original physical slots. Physical ties within a
    role are resolved by slot index.
    """

    def __init__(self, cfg, certificates, state):
        super().__init__(cfg, certificates)
        self.state = state
        self.base = physical_labels(cfg)
        if state.shell_roles is None:
            state.shell_roles = initial_roles(certificates.structure, cfg)

    def _views(self, params, graph_state, columns):
        nodes, states = dict(params.nodes), dict(graph_state.nodes)
        orders = {}
        for _, name in self._active_node_entries(columns):
            order = np.argsort(self.state.shell_roles[name], kind="stable")
            orders[name] = order
            nodes[name] = _ordered_node(nodes[name], order)
            states[name] = states[name]._replace(z_mu=states[name].z_mu[..., order])
        return params._replace(nodes=nodes), graph_state._replace(nodes=states), orders

    def _exchange(self, orders, name, inner, i, outer, j):
        # Keep the working permutation current across successive adjacent
        # exchanges on one node. Neither slot's parameters or moments move.
        order = orders[name]
        a, b = self.shell_slices[inner].start + i, self.shell_slices[outer].start + j
        order[a], order[b] = order[b], order[a]
        labels = self.state.shell_roles[name].copy()
        labels[order] = self.base
        self.state.shell_roles[name] = labels
        self.state.roles_revision += 1

    def apply_structural_edits(self, params, graph_state, persistent_state, active_columns, phi):
        if not self.cfg.exact_search.enable_structural_edits:
            return params
        view, states, orders = self._views(params, graph_state, active_columns)
        # Undo the gather with the *original* permutation. Only inhibition and
        # pruning write real parameters, even when a slot is also relabelled.
        inverse = {name: np.argsort(order) for name, order in orders.items()}

        def exchange(name, inner, i, outer, j):
            self._exchange(orders, name, inner, i, outer, j)

        edited = self._edit_nodes(view, states, tuple(orders), phi, exchange_roles=exchange)
        nodes = dict(params.nodes)
        for name, undo in inverse.items():
            nodes[name] = _ordered_node(edited.nodes[name], undo)
        params = params._replace(nodes=nodes)
        self.certificates.refresh_certificates(params, graph_state, persistent_state)
        return params

    def demotion_swap_candidates(self, params, graph_state, active_columns, phi, *, max_candidates):
        view, states, _ = self._views(params, graph_state, active_columns)
        return super().demotion_swap_candidates(view, states, active_columns, phi, max_candidates=max_candidates)

    def apply_demotion_swap(self, params, *, node_name, inner_shell, inner_index, outer_shell, outer_index):
        orders = {node_name: np.argsort(self.state.shell_roles[node_name], kind="stable")}
        self._exchange(orders, node_name, inner_shell, inner_index, outer_shell, outer_index)
        return params
