package task9

import (
	"math/rand"

	"OE/solver"
	"OE/task1"
	"OE/task2"
	"OE/task5"
)

// RecombineOp produces a single offspring tour from two parent tours.
type RecombineOp func(p *solver.Problem, p1, p2 []int, rng *rand.Rand) []int

// objective computes the total tour length plus selected node costs.
func objective(p *solver.Problem, path []int) int {
	total := 0
	for i, v := range path {
		total += p.Costs[v] + p.Dist[v][path[(i+1)%len(path)]]
	}
	return total
}

// undirectedEdge represents an undirected edge {u, v} with u < v.
type undirectedEdge struct {
	u, v int
}

func makeEdge(a, b int) undirectedEdge {
	if a < b {
		return undirectedEdge{a, b}
	}
	return undirectedEdge{b, a}
}

// extractCommonSubpaths finds all vertices present in both p1 and p2, and all
// undirected edges present in both cycles. It chains common edges into maximal
// subpaths (with isolated common vertices forming 1-node subpaths).
func extractCommonSubpaths(n int, p1, p2 []int) ([][]int, []bool) {
	inP1 := make([]bool, n)
	inP2 := make([]bool, n)
	for _, v := range p1 {
		inP1[v] = true
	}
	for _, v := range p2 {
		inP2[v] = true
	}

	commonNode := make([]bool, n)
	for i := 0; i < n; i++ {
		commonNode[i] = inP1[i] && inP2[i]
	}

	edgesP1 := make(map[undirectedEdge]bool, len(p1))
	for i := range p1 {
		u, v := p1[i], p1[(i+1)%len(p1)]
		edgesP1[makeEdge(u, v)] = true
	}

	// Build adjacency list of common edges (each common vertex has degree <= 2).
	adj := make([][]int, n)
	for i := range p2 {
		u, v := p2[i], p2[(i+1)%len(p2)]
		if edgesP1[makeEdge(u, v)] {
			adj[u] = append(adj[u], v)
			adj[v] = append(adj[v], u)
		}
	}

	visited := make([]bool, n)
	var subpaths [][]int

	// First extract open chains starting at endpoints (degree 0 or 1).
	for v := 0; v < n; v++ {
		if commonNode[v] && !visited[v] && len(adj[v]) <= 1 {
			var path []int
			curr := v
			for curr != -1 {
				visited[curr] = true
				path = append(path, curr)
				next := -1
				for _, nb := range adj[curr] {
					if !visited[nb] {
						next = nb
						break
					}
				}
				curr = next
			}
			subpaths = append(subpaths, path)
		}
	}

	// Edge case: if both parents share an identical full cycle (all degrees == 2),
	// break it into a single open path covering all nodes.
	for v := 0; v < n; v++ {
		if commonNode[v] && !visited[v] {
			var path []int
			curr := v
			for curr != -1 {
				visited[curr] = true
				path = append(path, curr)
				next := -1
				for _, nb := range adj[curr] {
					if !visited[nb] {
						next = nb
						break
					}
				}
				curr = next
			}
			subpaths = append(subpaths, path)
		}
	}

	return subpaths, commonNode
}

// reverseSlice reverses a slice in-place.
func reverseSlice(s []int) {
	for i, j := 0, len(s)-1; i < j; i, j = i+1, j-1 {
		s[i], s[j] = s[j], s[i]
	}
}

// RecombineCommonSubpaths implements Operator 1:
// 1. Locates all common nodes and edges between p1 and p2 as subpaths.
// 2. Fills remaining node slots up to 50% with random unselected vertices as 1-node subpaths.
// 3. Connects all subpaths in random order, randomly choosing which end to attach.
func RecombineCommonSubpaths(p *solver.Problem, p1, p2 []int, rng *rand.Rand) []int {
	n := len(p.Costs)
	target := len(p1)
	subpaths, used := extractCommonSubpaths(n, p1, p2)

	selectedCount := 0
	candidates := make([]int, 0, n)
	for i := 0; i < n; i++ {
		if used[i] {
			selectedCount++
		} else {
			candidates = append(candidates, i)
		}
	}

	// Add random unselected vertices until reaching target size.
	need := target - selectedCount
	perm := rng.Perm(len(candidates))
	for i := 0; i < need; i++ {
		subpaths = append(subpaths, []int{candidates[perm[i]]})
	}

	// Shuffle subpath order and randomly orient each subpath.
	rng.Shuffle(len(subpaths), func(i, j int) {
		subpaths[i], subpaths[j] = subpaths[j], subpaths[i]
	})

	offspring := make([]int, 0, target)
	for _, sp := range subpaths {
		if len(sp) > 1 && rng.Intn(2) == 1 {
			reverseSlice(sp)
		}
		offspring = append(offspring, sp...)
	}
	return offspring
}

// RecombineLNSRepair implements Operator 2:
// Takes p1 as the base tour, removes every node not present in p2 (preserving p1's
// relative order and traversal direction), and repairs using the LNS weighted-regret heuristic.
func RecombineLNSRepair(regretWeight float64) RecombineOp {
	return func(p *solver.Problem, p1, p2 []int, rng *rand.Rand) []int {
		n := len(p.Costs)
		inP2 := make([]bool, n)
		for _, v := range p2 {
			inP2[v] = true
		}

		kept := make([]int, 0, len(p1))
		for _, v := range p1 {
			if inP2[v] {
				kept = append(kept, v)
			}
		}

		// If parents are completely disjoint, seed with 1 random node from p1 so
		// ExtendAtBestRegretWeightedPosition has a valid starting cycle.
		if len(kept) == 0 {
			kept = append(kept, p1[rng.Intn(len(p1))])
		}

		return task2.ExtendAtBestRegretWeightedPosition(p, kept, true, regretWeight)
	}
}

// RecombineGreedySubpaths implements Operator 3 (Custom Operator):
// Preserves common subpaths from both parents, completes the vertex set with
// random unselected nodes, and stitches all subpaths together greedily using
// nearest-endpoint chaining instead of random concatenation.
func RecombineGreedySubpaths(p *solver.Problem, p1, p2 []int, rng *rand.Rand) []int {
	n := len(p.Costs)
	target := len(p1)
	subpaths, used := extractCommonSubpaths(n, p1, p2)

	selectedCount := 0
	var candidates []int
	for i := 0; i < n; i++ {
		if used[i] {
			selectedCount++
		} else {
			candidates = append(candidates, i)
		}
	}

	need := target - selectedCount
	if need > 0 {
		perm := rng.Perm(len(candidates))
		for i := 0; i < need; i++ {
			subpaths = append(subpaths, []int{candidates[perm[i]]})
		}
	}

	// Start from a random subpath and greedily append the nearest unvisited subpath end.
	m := len(subpaths)
	placed := make([]bool, m)
	startIdx := rng.Intn(m)
	placed[startIdx] = true

	offspring := make([]int, 0, target)
	if len(subpaths[startIdx]) > 1 && rng.Intn(2) == 1 {
		reverseSlice(subpaths[startIdx])
	}
	offspring = append(offspring, subpaths[startIdx]...)

	for step := 1; step < m; step++ {
		tail := offspring[len(offspring)-1]
		bestIdx := -1
		bestReverse := false
		bestDist := int(^uint(0) >> 1) // max int

		for i := 0; i < m; i++ {
			if placed[i] {
				continue
			}
			sp := subpaths[i]
			// Option A: attach sp as-is (tail -> sp[0])
			dHead := p.Dist[tail][sp[0]]
			if dHead < bestDist {
				bestDist = dHead
				bestIdx = i
				bestReverse = false
			}
			// Option B: attach sp reversed (tail -> sp[last])
			if len(sp) > 1 {
				dTail := p.Dist[tail][sp[len(sp)-1]]
				if dTail < bestDist {
					bestDist = dTail
					bestIdx = i
					bestReverse = true
				}
			}
		}

		placed[bestIdx] = true
		chosen := subpaths[bestIdx]
		if bestReverse {
			reverseSlice(chosen)
		}
		offspring = append(offspring, chosen...)
	}

	return offspring
}

// individual holds a tour and its precomputed objective value.
type individual struct {
	tour []int
	obj  int
}

// initPopulation builds an elite population of popSize distinct local optima.
// Uniqueness is enforced by objective value (no two individuals share the same objective).
func initPopulation(p *solver.Problem, popSize int, seedBase int) []individual {
	pop := make([]individual, 0, popSize)
	seenObj := make(map[int]bool, popSize)

	attempt := 0
	// Safety cap avoids an infinite loop on tiny/degenerate instances.
	maxAttempts := popSize * 50
	for len(pop) < popSize && attempt < maxAttempts {
		tour := (&task1.RandomSolution{}).Solve(p, seedBase+attempt*7919)
		tour = task5.ImprovePathLM(p, tour)
		obj := objective(p, tour)
		attempt++

		if seenObj[obj] {
			continue
		}
		seenObj[obj] = true
		pop = append(pop, individual{tour: tour, obj: obj})
	}
	if len(pop) < popSize {
		println("Warning: Could not generate full population of distinct local optima. Generated", len(pop), "individuals.")
	}
	return pop
}
