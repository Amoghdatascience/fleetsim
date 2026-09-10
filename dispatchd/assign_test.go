package main

import (
	"math"
	"math/rand"
	"testing"
)

func bruteForce(cost []float64, n, m int) float64 {
	perm := make([]int, m)
	for i := range perm {
		perm[i] = i
	}
	best := math.Inf(1)
	var rec func(row int, used []bool, acc float64)
	rec = func(row int, used []bool, acc float64) {
		if row == n {
			if acc < best {
				best = acc
			}
			return
		}
		for j := 0; j < m; j++ {
			if used[j] {
				continue
			}
			used[j] = true
			rec(row+1, used, acc+cost[row*m+j])
			used[j] = false
		}
	}
	rec(0, make([]bool, m), 0)
	return best
}

func TestSolveMatchesBruteForce(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for trial := 0; trial < 300; trial++ {
		n := 1 + rng.Intn(6)
		m := n + rng.Intn(3) // rows <= cols
		if trial%3 == 0 {
			n, m = m, n // and the transposed path
		}
		cost := make([]float64, n*m)
		for i := range cost {
			cost[i] = float64(rng.Intn(40)) // integer costs: ties everywhere
		}
		got := TotalCost(cost, m, Solve(cost, n, m))
		var want float64
		if n <= m {
			want = bruteForce(cost, n, m)
		} else {
			tr := make([]float64, n*m)
			for i := 0; i < n; i++ {
				for j := 0; j < m; j++ {
					tr[j*n+i] = cost[i*m+j]
				}
			}
			want = bruteForce(tr, m, n)
		}
		if math.Abs(got-want) > 1e-9 {
			t.Fatalf("trial %d (%dx%d): got %v want %v", trial, n, m, got, want)
		}
	}
}

func TestSolveAssignsEveryShorterSide(t *testing.T) {
	rng := rand.New(rand.NewSource(11))
	for trial := 0; trial < 100; trial++ {
		n, m := 1+rng.Intn(8), 1+rng.Intn(8)
		cost := make([]float64, n*m)
		for i := range cost {
			cost[i] = rng.Float64() * 100
		}
		rowsol := Solve(cost, n, m)
		assigned, seen := 0, map[int]bool{}
		for _, j := range rowsol {
			if j < 0 {
				continue
			}
			if seen[j] {
				t.Fatalf("column %d assigned twice", j)
			}
			seen[j] = true
			assigned++
		}
		if want := min(n, m); assigned != want {
			t.Fatalf("%dx%d: assigned %d, want %d", n, m, assigned, want)
		}
	}
}

func TestSolveHandlesNegativeCosts(t *testing.T) {
	// Charging rows carry negative cost when urgency exceeds the trip; a solver
	// that assumed non-negative costs would silently decline every one.
	cost := []float64{5, -3, 2, 8, 1, -7}
	rowsol := Solve(cost, 2, 3)
	if got := TotalCost(cost, 3, rowsol); math.Abs(got-(-10)) > 1e-9 {
		t.Fatalf("got %v want -10 (rowsol %v)", got, rowsol)
	}
}

func TestEmpty(t *testing.T) {
	if got := Solve(nil, 0, 0); len(got) != 0 {
		t.Fatalf("got %v", got)
	}
}
