package main

import "math"

// Solve finds a minimum-cost assignment for a rectangular cost matrix stored
// row-major as nRows x nCols. It returns rowsol, where rowsol[i] is the column
// assigned to row i, or -1 if row i is unassigned. Exactly min(nRows, nCols)
// pairs are made.
//
// Jonker-Volgenant with dual potentials and shortest augmenting paths -- the
// same family scipy.optimize.linear_sum_assignment uses. That matters for the
// parity harness: both sides find an optimal assignment, so total cost must
// agree exactly. Which optimal assignment each finds is a different question,
// because zone-quantised costs produce ties almost everywhere.
func Solve(cost []float64, nRows, nCols int) []int {
	if nRows == 0 || nCols == 0 {
		return make([]int, nRows)
	}
	// The algorithm requires rows <= cols. Transposing and inverting the answer
	// is cheaper and less error-prone than a second implementation.
	if nRows > nCols {
		t := make([]float64, nRows*nCols)
		for i := 0; i < nRows; i++ {
			for j := 0; j < nCols; j++ {
				t[j*nRows+i] = cost[i*nCols+j]
			}
		}
		colsol := Solve(t, nCols, nRows) // colsol[j] = row assigned to column j
		rowsol := make([]int, nRows)
		for i := range rowsol {
			rowsol[i] = -1
		}
		for j, i := range colsol {
			if i >= 0 {
				rowsol[i] = j
			}
		}
		return rowsol
	}

	const inf = math.MaxFloat64
	n, m := nRows, nCols

	u := make([]float64, n+1) // dual potentials, rows
	v := make([]float64, m+1) // dual potentials, columns
	p := make([]int, m+1)     // p[j] = row assigned to column j, 1-indexed
	way := make([]int, m+1)   // predecessor column on the augmenting path

	minv := make([]float64, m+1)
	used := make([]bool, m+1)

	for i := 1; i <= n; i++ {
		p[0] = i
		j0 := 0
		for j := 0; j <= m; j++ {
			minv[j] = inf
			used[j] = false
		}
		for {
			used[j0] = true
			i0 := p[j0]
			delta := inf
			j1 := -1
			for j := 1; j <= m; j++ {
				if used[j] {
					continue
				}
				cur := cost[(i0-1)*m+(j-1)] - u[i0] - v[j]
				if cur < minv[j] {
					minv[j] = cur
					way[j] = j0
				}
				if minv[j] < delta {
					delta = minv[j]
					j1 = j
				}
			}
			for j := 0; j <= m; j++ {
				if used[j] {
					u[p[j]] += delta
					v[j] -= delta
				} else {
					minv[j] -= delta
				}
			}
			j0 = j1
			if p[j0] == 0 {
				break
			}
		}
		// Walk the augmenting path back, flipping assignments.
		for j0 != 0 {
			j1 := way[j0]
			p[j0] = p[j1]
			j0 = j1
		}
	}

	rowsol := make([]int, n)
	for i := range rowsol {
		rowsol[i] = -1
	}
	for j := 1; j <= m; j++ {
		if p[j] > 0 {
			rowsol[p[j]-1] = j - 1
		}
	}
	return rowsol
}

// TotalCost sums the cost of an assignment. Used by the parity harness: it is
// the quantity two optimal solvers must agree on, and the one that stays
// meaningful when they disagree on individual pairings.
func TotalCost(cost []float64, nCols int, rowsol []int) float64 {
	total := 0.0
	for i, j := range rowsol {
		if j >= 0 {
			total += cost[i*nCols+j]
		}
	}
	return total
}
