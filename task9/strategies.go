package task9

import (
	"fmt"
	"math/rand"
	"time"

	"OE/solver"
	"OE/task5"
)

// DefaultPopSize is the elite population size specified for the HEA.
const DefaultPopSize = 20

// HEA is a steady-state Hybrid Evolutionary Algorithm stopping after Budget.
type HEA struct {
	Label       string // optional remark appended to the name
	OpName      string
	RecombineOp RecombineOp
	UseLS       bool
	PopSize     int
	Budget      time.Duration
	iters       []int
}

func NewHEA(opName string, op RecombineOp, useLS bool, budget time.Duration) *HEA {
	return &HEA{
		OpName:      opName,
		RecombineOp: op,
		UseLS:       useLS,
		PopSize:     DefaultPopSize,
		Budget:      budget,
	}
}

var _ solver.Strategy = (*HEA)(nil)

func (s *HEA) Name() string {
	if s.UseLS {
		return fmt.Sprintf("HEA-%s+LS%s", s.OpName, s.Label)
	}
	return fmt.Sprintf("HEA-%s%s", s.OpName, s.Label)
}

func (s *HEA) Solve(p *solver.Problem, iteration int) []int {
	path, n := runHEA(p, s.Budget, iteration, s.PopSize, s.UseLS, s.RecombineOp)
	s.iters = append(s.iters, n)
	return path
}

// Iterations returns the number of steady-state recombinations performed per run.
func (s *HEA) Iterations() []int { return s.iters }

// runHEA executes the steady-state hybrid evolutionary algorithm until budget elapses.
func runHEA(
	p *solver.Problem,
	budget time.Duration,
	iteration int,
	popSize int,
	useLS bool,
	recombine RecombineOp,
) ([]int, int) {
	start := time.Now()
	rng := rand.New(rand.NewSource(int64(iteration)*104729 + 17))

	// 1. Initialize elite population using local search (always applied on init).
	pop := initPopulation(p, popSize, iteration*1_000_003)

	// Track objective values present in the population to forbid duplicates.
	inPop := make(map[int]bool, popSize)
	for _, ind := range pop {
		inPop[ind.obj] = true
	}

	iters := 0
	for time.Since(start) < budget && len(pop) >= 2 {
		// 2. Uniform parent selection (two distinct parents).
		i1 := rng.Intn(len(pop))
		i2 := rng.Intn(len(pop) - 1)
		if i2 >= i1 {
			i2++
		}

		// 3. Recombination + optional Local Search.
		childTour := recombine(p, pop[i1].tour, pop[i2].tour, rng)
		if useLS {
			childTour = task5.ImprovePathLM(p, childTour)
		}
		childObj := objective(p, childTour)
		iters++

		// 4. Reject if a solution with the exact same objective already exists.
		if inPop[childObj] {
			continue
		}

		// 5. Find the worst individual in the population.
		worstIdx := 0
		for i := 1; i < len(pop); i++ {
			if pop[i].obj > pop[worstIdx].obj {
				worstIdx = i
			}
		}

		// 6. Steady-state replacement: replace worst if offspring is strictly better.
		if childObj < pop[worstIdx].obj {
			delete(inPop, pop[worstIdx].obj)
			pop[worstIdx] = individual{tour: childTour, obj: childObj}
			inPop[childObj] = true
		}
	}

	// Return the best individual in the final population.
	bestIdx := 0
	for i := 1; i < len(pop); i++ {
		if pop[i].obj < pop[bestIdx].obj {
			bestIdx = i
		}
	}
	return pop[bestIdx].tour, iters
}
