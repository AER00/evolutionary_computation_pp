package task10

import (
	"fmt"
	"time"

	"OE/solver"
	"OE/task9"
)

const (
	// DefaultPopSize is the population size of every island.
	DefaultPopSize = 20
	// DefaultIslands is the default number of islands (threads).
	DefaultIslands = 4
	// DefaultInterval is the default number of recombinations between migrations.
	DefaultInterval = 100
)

// IslandHEA is the island-model HEA stopping after a time budget.
type IslandHEA struct {
	name  string
	cfg   config
	iters []int
}

var _ solver.Strategy = (*IslandHEA)(nil)

// NewIslandHEA creates the algorithm. Island i uses the recombination operator
// i mod 3, so with fewer than three islands not every operator is used.
// An interval of 0 disables migration.
func NewIslandHEA(islands, interval int, regretWeight float64, budget time.Duration) *IslandHEA {
	islands = max(islands, 1)
	name := fmt.Sprintf("IslandHEA-k%d-M%d", islands, interval)
	if interval <= 0 || islands == 1 {
		name = fmt.Sprintf("IslandHEA-k%d-nomigration", islands)
	}
	return &IslandHEA{
		name: name,
		cfg: config{
			islands:  islands,
			popSize:  DefaultPopSize,
			interval: interval,
			budget:   budget,
			ops: []task9.RecombineOp{
				task9.RecombineCommonSubpaths,
				task9.RecombineLNSRepair(regretWeight),
				task9.RecombineGreedySubpaths,
			},
		},
	}
}

func (s *IslandHEA) Name() string { return s.name }

func (s *IslandHEA) Solve(p *solver.Problem, iteration int) []int {
	path, n := runIslands(p, s.cfg, iteration)
	s.iters = append(s.iters, n)
	return path
}

// Iterations returns the total recombinations of all islands, per run.
func (s *IslandHEA) Iterations() []int { return s.iters }
