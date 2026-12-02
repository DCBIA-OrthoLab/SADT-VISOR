"""The flood fill that turns a patch outline into a patch.

Upstream ran it on the GPU with torch (`.cuda()`, later `.to(gpu())`): batches
of vertex ids compared against every labelled vertex, a thousand at a time. What
it computes is a breadth-first walk on the mesh's vertex graph, which numpy does
on a CPU in a fraction of a second on a 300k-point arch -- so the tool needs no
GPU, no torch, and runs the same on a Mac, a Linux server or a laptop.

The result is upstream's, vertex for vertex: the outline vertices stay labelled,
and every vertex reachable from the seed's one-ring without crossing the outline
is labelled too.
"""

import numpy as np


def vertex_graph(F, n_points):
    """`(offsets, neighbours)`: the vertices sharing a triangle edge with each vertex.

    `neighbours[offsets[v]:offsets[v + 1]]` are the neighbours of `v`, sorted.
    """
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    # One int64 per (from, to) pair: np.unique on 1-D sorts the same pairs in
    # the same order as axis=0, several times faster.
    keys = np.unique(edges[:, 0] * np.int64(n_points) + edges[:, 1])
    edges = np.stack([keys // n_points, keys % n_points], axis=1)
    offsets = np.searchsorted(edges[:, 0], np.arange(n_points + 1))
    return offsets, edges[:, 1]


def neighbours_of(vertices, graph):
    """Every neighbour of `vertices`, with repetitions."""
    offsets, neighbours = graph
    vertices = np.asarray(vertices, dtype=np.int64)
    starts = offsets[vertices]
    counts = offsets[vertices + 1] - starts
    total = int(counts.sum())
    if not total:
        return np.empty(0, dtype=np.int64)
    first = np.repeat(starts - np.cumsum(counts) + counts, counts)
    return neighbours[np.arange(total) + first]


def Dilation(arg_point, F, texture, surf=None):
    """Label everything reachable from `arg_point` without crossing `texture`.

    `texture` holds 1 on the outline and 0 elsewhere; the returned array (float32,
    as upstream's) holds 1 on the outline and on the region it encloses around
    the seed. The seed's own triangles are labelled whatever the outline says,
    as upstream did. `surf` is accepted for upstream's signature and not read:
    the triangles `F` carry the same connectivity.
    """
    texture = np.asarray(texture, dtype=np.float32).copy()
    n_points = texture.shape[0]
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    graph = vertex_graph(F, n_points)

    seed = int(arg_point)
    ring = np.unique(F[np.any(F == seed, axis=1)])
    labelled = texture == 1
    labelled[ring] = True
    frontier = ring
    while frontier.size:
        candidates = np.unique(neighbours_of(frontier, graph))
        frontier = candidates[~labelled[candidates]]
        labelled[frontier] = True

    texture[labelled] = 1
    return texture
