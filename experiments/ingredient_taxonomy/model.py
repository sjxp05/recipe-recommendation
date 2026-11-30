"""Recipe-specific pair features for the fixed-order GraphSAGE scorer."""

import torch
import torch.nn.functional as F


def model_for(base, keys, features, width):
    class PairInputEncoder(base):
        def score(
            self, ingredient_x, recipe_embeddings, edges, weights, pairs, generator=None
        ):
            # Each spelling keeps its own self state. Forward GRU pools messages at the shared ID.
            def locate(index):
                return torch.searchsorted(keys, index[0] * width + index[1])

            # Project each required pair only once across context and scored pairs.
            both = torch.cat((locate(edges), locate(pairs)))
            edge_count = edges.shape[1]
            selected, inverse = torch.unique(both, return_inverse=True)
            hidden = F.relu(self.input(features[selected]))
            destinations = recipe_embeddings.new_zeros(
                width, recipe_embeddings.shape[1]
            )
            node_ids = keys[selected].remainder(width)
            recipes = recipe_embeddings
            rev_edges = torch.stack((inverse[:edge_count], edges[0]))
            for layer, (conv, reverse) in enumerate(
                zip(self.convs, self.reverse_convs)
            ):
                neighbors = conv.aggregate(
                    recipes, destinations, edges, weights, generator
                )
                updated = conv.target(hidden) + conv.source(neighbors)[node_ids]
                recipes = recipes + reverse(
                    hidden, recipes, rev_edges, weights, generator
                )
                hidden = F.relu(updated) if layer + 1 < len(self.convs) else updated
            left = F.normalize(
                self.recipe_head(F.normalize(recipes[pairs[0]], dim=-1)), dim=-1
            )
            right = F.normalize(
                self.ingredient_head(F.normalize(hidden[inverse[edge_count:]], dim=-1)),
                dim=-1,
            )
            return (left * right).sum(-1) * self.logit_scale.exp().clamp(
                max=100
            ) + self.bias

    return PairInputEncoder


def verify(base):
    torch.manual_seed(31)
    nodes, recipes = torch.randn(3, 7), torch.randn(4, 5)
    pairs = torch.tensor([[0, 1, 2, 3], [0, 0, 2, 1]])
    keys = pairs[0] * 3 + pairs[1]
    features = nodes[pairs[1]].clone()
    original = base(7, 5, 2, "gru", "fixed").eval()
    model = model_for(base, keys, features, 3)(7, 5, 2, "gru", "fixed").eval()
    model.load_state_dict(original.state_dict())
    for edges in (pairs[:, :3], pairs[:, :0]):
        weights = torch.linspace(0.1, 0.4, edges.shape[1])
        torch.testing.assert_close(
            model.score(nodes, recipes, edges, weights, pairs),
            original.score(nodes, recipes, edges, weights, pairs),
            atol=1e-6,
            rtol=1e-5,
        )
    empty = pairs[:, :0]
    before = model.score(nodes, recipes, empty, torch.empty(0), pairs)
    features[1].add_(5)
    after = model.score(nodes, recipes, empty, torch.empty(0), pairs)
    assert torch.equal(before[[0, 2, 3]], after[[0, 2, 3]]) and not torch.allclose(
        before[1], after[1]
    )
