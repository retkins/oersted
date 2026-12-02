//! Gauss-Legendre quadrature in one dimension

use core::panic;
use std::f64::consts::PI;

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

/// Compute Gauss-Legendre quadrature points on the interval [-1, 1]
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
                // let m: String = format!("GL Quadrature failed to converge with error: {:.6e}\n", err);
                panic!();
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
}
