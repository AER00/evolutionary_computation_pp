// Package task10 implements an island-model hybrid evolutionary algorithm.
// Every island runs in its own goroutine, keeps its own population and random
// generator, and periodically sends its best solution to the next island.
package task10

import (
	"math/rand"
	"sync"
	"time"

	"OE/solver"
	"OE/task1"
	"OE/task5"
	"OE/task9"
)

// individual is a tour and its objective value. A tour is never modified once
// it is in a population, so islands can safely share it.
type individual struct {
	tour []int
	obj  int
}

// population is an elite set with unique objective values.
type population struct {
	members []individual
	seen    map[int]bool
}

// objective computes the total tour length plus selected node costs.
func objective(p *solver.Problem, path []int) int {
	total := 0
	for i, v := range path {
		total += p.Costs[v] + p.Dist[v][path[(i+1)%len(path)]]
	}
	return total
}

// newPopulation builds up to size distinct local optima. It stops early when
// the deadline passes, but always creates at least two if it can.
func newPopulation(p *solver.Problem, size, seedBase int, deadline time.Time) *population {
	pop := &population{seen: make(map[int]bool, size)}
	for attempt := 0; len(pop.members) < size && attempt < size*50; attempt++ {
		if len(pop.members) >= 2 && time.Now().After(deadline) {
			break
		}
		tour := (&task1.RandomSolution{}).Solve(p, seedBase+attempt*7919)
		tour = task5.ImprovePathLM(p, tour)
		obj := objective(p, tour)
		if pop.seen[obj] {
			continue
		}
		pop.seen[obj] = true
		pop.members = append(pop.members, individual{tour, obj})
	}
	return pop
}

// insert replaces the worst member if c is new and strictly better.
func (pop *population) insert(c individual) {
	if pop.seen[c.obj] {
		return
	}
	worst := 0
	for i, m := range pop.members {
		if m.obj > pop.members[worst].obj {
			worst = i
		}
	}
	if c.obj < pop.members[worst].obj {
		delete(pop.seen, pop.members[worst].obj)
		pop.members[worst] = c
		pop.seen[c.obj] = true
	}
}

func (pop *population) best() individual {
	best := pop.members[0]
	for _, m := range pop.members[1:] {
		if m.obj < best.obj {
			best = m
		}
	}
	return best
}

type config struct {
	islands  int
	popSize  int
	interval int // recombinations between migrations, 0 disables migration
	budget   time.Duration
	ops      []task9.RecombineOp
}

// evolve runs one island until the deadline.
func evolve(
	p *solver.Problem,
	cfg config,
	id, iteration int,
	deadline time.Time,
	in <-chan individual,
	out chan<- individual,
) (individual, int) {
	seed := iteration*1_000_003 + id*15_485_863
	rng := rand.New(rand.NewSource(int64(seed) + 17))
	pop := newPopulation(p, cfg.popSize, seed, deadline)
	op := cfg.ops[id%len(cfg.ops)]

	iters := 0
	for len(pop.members) >= 2 && time.Now().Before(deadline) {
		// Take a migrant if one is waiting, without blocking.
		select {
		case m := <-in:
			pop.insert(m)
		default:
		}

		i := rng.Intn(len(pop.members))
		j := rng.Intn(len(pop.members) - 1)
		if j >= i {
			j++
		}
		child := op(p, pop.members[i].tour, pop.members[j].tour, rng)
		child = task5.ImprovePathLM(p, child)
		pop.insert(individual{child, objective(p, child)})
		iters++

		// Send the best solution on; drop it if the inbox is still full.
		if cfg.islands > 1 && cfg.interval > 0 && iters%cfg.interval == 0 {
			select {
			case out <- pop.best():
			default:
			}
		}
	}
	return pop.best(), iters
}

// runIslands runs all islands in parallel on a ring and returns the best tour
// and the total number of recombinations.
func runIslands(p *solver.Problem, cfg config, iteration int) ([]int, int) {
	deadline := time.Now().Add(cfg.budget)

	inbox := make([]chan individual, cfg.islands)
	for i := range inbox {
		inbox[i] = make(chan individual, 1)
	}
	bests := make([]individual, cfg.islands)
	iters := make([]int, cfg.islands)

	var wg sync.WaitGroup
	for id := range cfg.islands {
		wg.Add(1)
		go func() {
			defer wg.Done()
			bests[id], iters[id] = evolve(p, cfg, id, iteration, deadline,
				inbox[id], inbox[(id+1)%cfg.islands])
		}()
	}
	wg.Wait()

	best, total := bests[0], 0
	for id, b := range bests {
		total += iters[id]
		if b.obj < best.obj {
			best = b
		}
	}
	return best.tour, total
}
