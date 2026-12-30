from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass


RELATIONS = ("previous", "reply", "speaker")


@dataclass(frozen=True)
class Neighborhood:
    nodes: tuple
    edges: tuple


class Conversations:
    def __init__(self, messages):
        self.groups = defaultdict(list)
        for message in messages:
            self.groups[message.thread, message.split].append(message)
        for thread, items in self.groups.items():
            items.sort(key=lambda item: (item.timestamp, item.id))
        self.index = {key: {m.id: m for m in items} for key, items in self.groups.items()}
        self.times = {thread: [m.timestamp for m in items] for thread, items in self.groups.items()}

    def prefix(self, target, window):
        key = (target.thread, target.split)
        items = self.groups[key]
        stop = bisect_left(self.times[key], target.timestamp)
        by_id = self.index[key]
        chosen = {}
        child = target
        while len(chosen) < window and (parent := by_id.get(child.parent)) is not None:
            if not 0 < parent.timestamp < child.timestamp:
                break
            chosen[parent.id] = parent
            child = parent
        for index in range(stop - 1, -1, -1):
            if len(chosen) >= window or items[index].timestamp <= 0:
                break
            item = items[index]
            chosen.setdefault(item.id, item)
        nodes = tuple(sorted(chosen.values(), key=lambda item: (item.timestamp, item.id))) + (target,)
        positions = {m.id: i for i, m in enumerate(nodes)}
        speakers = {}
        edges = []
        for dst, message in enumerate(nodes):
            if dst and nodes[dst - 1].timestamp < message.timestamp:
                edges.append((dst - 1, dst, 0))
            src = positions.get(message.parent)
            if src is not None and nodes[src].timestamp < message.timestamp:
                edges.append((src, dst, 1))
            src = speakers.get(message.speaker)
            if src is not None and nodes[src].timestamp < message.timestamp:
                edges.append((src, dst, 2))
            if message.speaker is not None:
                speakers[message.speaker] = dst
        return Neighborhood(nodes, tuple(edges))


def diagnostics(neighborhoods):
    from collections import defaultdict
    relation_counts = Counter()
    totals = Counter()
    for graph in neighborhoods:
        target = graph.nodes[-1]
        if any(not (0 < node.timestamp < target.timestamp and node.thread == target.thread and
                    node.split == target.split) for node in graph.nodes[:-1]):
            raise ValueError(f"Invalid context for {target.id}")
        count = len(graph.nodes)
        totals["graphs"] += 1
        totals["nodes"] += count
        totals["typed_edges"] += len(graph.edges)
        adjacent = defaultdict(set)
        incoming = defaultdict(set)
        for src, dst, kind in graph.edges:
            if not 0 <= src < dst < count or graph.nodes[src].timestamp >= graph.nodes[dst].timestamp:
                raise ValueError(f"Invalid directed edge in prefix for {target.id}")
            adjacent[src].add(dst)
            adjacent[dst].add(src)
            incoming[dst].add(src)
            relation_counts[RELATIONS[kind]] += 1
        unseen = set(range(count))
        totals["isolated_nodes"] += count - len(adjacent)
        while unseen:
            queue = [unseen.pop()]
            totals["weak_components"] += 1
            while queue:
                fresh = unseen & adjacent[queue.pop()]
                unseen -= fresh
                queue.extend(fresh)
        first = incoming[count - 1]
        second = {src for parent in first for src in incoming[parent]}
        totals["reachable_within_one_hop"] += len(first)
        totals["isolated_targets"] += not first
        totals["targets_with_prior_text"] += count > 1
        totals["reachable_within_two_hops"] += len(first | second)
        totals["targets_with_context"] += bool(first)
        totals["targets_with_parent_outside_prefix"] += bool(graph.nodes[-1].parent) and all(
            node.id != graph.nodes[-1].parent for node in graph.nodes
        )
    return {**totals, "relations": dict(relation_counts),
            "mean_typed_indegree": totals["typed_edges"] / max(1, totals["nodes"])}
