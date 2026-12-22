package task10

import (
	"fmt"
	"strings"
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
	// Label is an optional remark appended to the name.
	Label string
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
	all := []struct {
		name string
		op   task9.RecombineOp
	}{
		{"Op1", task9.RecombineCommonSubpaths},
		{"Op2", task9.RecombineLNSRepair(regretWeight)},
		{"Op3", task9.RecombineGreedySubpaths},
	}

	ops := make([]task9.RecombineOp, len(all))
	for i, o := range all {
		ops[i] = o.op
	}
	// One entry per island, in island order.
	used := make([]string, islands)
	for i := range used {
		used[i] = all[i%len(all)].name
	}

	migration := fmt.Sprintf("M%d", interval)
	if interval <= 0 || islands == 1 {
		migration = "nomigration"
	}
	return &IslandHEA{
		name: fmt.Sprintf("IslandHEA[%s]+LS-k%d-%s", strings.Join(used, ","), islands, migration),
		cfg: config{
			islands:  islands,
			popSize:  DefaultPopSize,
			interval: interval,
			budget:   budget,
			ops:      ops,
		},
	}
}

func (s *IslandHEA) Name() string { return s.name + s.Label }

func (s *IslandHEA) Solve(p *solver.Problem, iteration int) []int {
	path, n := runIslands(p, s.cfg, iteration)
	s.iters = append(s.iters, n)
	return path
}

// Iterations returns the total recombinations of all islands, per run.
func (s *IslandHEA) Iterations() []int { return s.iters }
