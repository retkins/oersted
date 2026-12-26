//! Gauss-Legendre quadrature in one dimension

use core::panic;
use std::f64::consts::PI;

use crate::check_lengths;

// Compute the Legendre polynomial of a specified order at `x`, and its derivative,
// without using recursion
//
// Returns: (l, dl)
fn legendre(n: usize, x: f64) -> (f64, f64) {
    let mut pn1: f64 = x;
    let mut pn2: f64 = 1.0;
    let mut pn: f64 = 0.0;
    let mut pn_p: f64 = 0.0;

    if n == 0 {
        (1.0, 0.0)
    } else if n == 1 {
        (x, 1.0)
    } else {
        for i in 2..n + 1 {
            let nf = i as f64;
            pn = ((2.0 * nf - 1.0) / nf) * x * pn1 - ((nf - 1.0) / nf) * pn2;
            pn_p = (nf / (x * x - 1.0)) * (x * pn - pn1);
            pn2 = pn1;
            pn1 = pn;
        }
        (pn, pn_p)
    }
}

// Compute the initial guess for the `i`th node of an `n`-order polynomial
// as ``` x0 = cos(pi * (i-0.25) / (n + 0.5)) ```
// for ``` i in [0,n-1] ```
fn initial_guess(i: usize, n: usize) -> f64 {
    // Guess is defined for [1,n]
    let guess = (PI * (i as f64 + 1.0) - 0.25) / (n as f64 + 0.5);
    guess.cos()
}

/// Compute Gauss-Legendre quadrature points on the interval [-1, 1] using an
/// iterative method
///
/// # Panics
/// Panics if it fails to converge on a solution for the quadrature points.
///
/// Returns: (nodes, weights)
pub fn gl_quadrature(order: usize, tol: f64) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; order];
    let mut weights = vec![0.0; order];

    let itmax: usize = 100;

    for i in 0..order {
        let x0 = initial_guess(i, order);
        let mut x = x0;

        for it in 0..itmax {
            let (l, dl) = legendre(order, x);
            let xnew: f64 = x - l / dl;
            let err = (xnew - x).abs();
            if err < tol {
                x = xnew;
                break;
            }
            x = xnew;

            if it == itmax - 1 {
                panic!("Failed to converge on a solution for the GL quadruature points.");
            }
        }

        nodes[i] = x;
        let (_, dl) = legendre(order, x);
        weights[i] = 2.0 / ((1.0 - x.powi(2)) * dl.powi(2));
    }

    (nodes, weights)
}

/// Integrate a function `f(x)` over the interval `[a,b]`
pub fn gl_integrate(f: fn(x: f64) -> f64, a: f64, b: f64, order: usize) -> f64 {
    let (nodes, weights) = gl_quadrature(order, 1e-12);

    let mut s = 0.0;
    for i in 0..order {
        let x = 0.5 * (b - a) * nodes[i] + 0.5 * (a + b);
        s += weights[i] * f(x);
    }

    0.5 * (b - a) * s
}

/// Create a 'square' quadrature grid given r/z limits
/// Writes (r, z, w) to `out` for each of the points in the target grid
pub fn quad_grid(
    rlims: (f64, f64),
    zlims: (f64, f64),
    gl_nodes: &[f64],
    gl_weights: &[f64],
    out: (&mut [f64], &mut [f64], &mut [f64]),
) {
    let (r, z, w) = out;
    let n = check_lengths!(gl_nodes, gl_weights);
    let n_pts = check_lengths!(r, z, w);
    assert!(n * n == n_pts);

    let (rmin, rmax) = rlims;
    let (zmin, zmax) = zlims;
    let rc: f64 = 0.5 * (rmin + rmax);
    let zc: f64 = 0.5 * (zmin + zmax);
    let half_width: f64 = 0.5 * (rmax - rmin);
    let half_height: f64 = 0.5 * (zmax - zmin);

    // Outer over z, inner over r
    for i in 0..n {
        for j in 0..n {
            let k = i * n + j;
            r[k] = rc + gl_nodes[j] * half_width;
            z[k] = zc + gl_nodes[i] * half_height;
            w[k] = half_width * half_height * gl_weights[i] * gl_weights[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exp(x: f64) -> f64 {
        x.exp()
    }

    #[test]
    fn test_gl_integrate() {
        let order: usize = 6;
        let a: f64 = 0.0;
        let b: f64 = 3.0;

        // Integral of exp(x) is exp(x) + C
        let expected = b.exp() - a.exp();
        let gl_result = gl_integrate(exp, a, b, order);

        assert!(((expected - gl_result) / expected).abs() < 1e-8);
    }

    #[test]
    fn test_grid_area() {
        let rlims = (1.0, 3.0);
        let zlims = (-2.0, 3.5);
        let area_expected: f64 = (rlims.1 - rlims.0) * (zlims.1 - zlims.0);

        let (nodes, weights) = gl_quadrature(10, 1e-12);
        let n = nodes.len();
        let (mut r, mut z, mut w) = (vec![0.0; n * n], vec![0.0; n * n], vec![0.0; n * n]);
        quad_grid(rlims, zlims, &nodes, &weights, (&mut r, &mut z, &mut w));

        let w_sum: f64 = w.iter().sum();
        assert!((w_sum - area_expected).abs() < 1e-12);
    }
}
