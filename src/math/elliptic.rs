//! Elliptic integrals

use std::f64::consts::PI;

/// Compute the generalized complete elliptic integral as defined by Bulirsch
///
/// # Args
/// * `kc`: complementary modulus
/// * `p`: scalar
/// * `c`: scalar
/// * `s`: scalar
/// * `errtol`: convergence criteria
/// * `max_iterations`: prevents infinite looping
///
/// # Returns
/// Value of the elliptic integral and the number of iterations to convergence
///
/// # Notes
/// This function generally converges in 4-8 iterations for most values of the input
/// arguments.
///
///
/// # References:
/// * [ellip.rs](https://docs.rs/ellip/latest/src/ellip/bulirsch/cel.rs.html#68-70)
/// * [Magnetic-Field-Modeling](https://github.com/ApeParrot/Magnetic-Field-Modeling/blob/master/00%20-%20Older%20Versions/Functions%20and%20Scripts/GeneralizedEllipke.m)
/// * [elfun](https://people.sc.fsu.edu/~jburkardt/m_src/elfun/elfun.html)
/// * [Derby & Olbert, 2010](https://www.researchgate.net/publication/45873829_Cylindrical_Magnets_and_Ideal_Solenoids)
pub fn cel(kc: f64, p: f64, c: f64, s: f64, errtol: f64, max_iterations: usize) -> (f64, usize) {
    if kc.abs() < errtol {
        return (f64::NAN, 0_usize);
    }

    let mut k: f64 = kc.abs();
    let mut pp: f64 = p;
    let mut cc: f64 = c;
    let mut ss: f64 = s;
    let mut em: f64 = 1.0;
    let mut f: f64;
    let mut g: f64;
    let mut q: f64;

    if p > 0.0 {
        pp = p.sqrt();
        ss = s / pp;
    } else {
        f = kc.powi(2);

        q = 1.0 - f;
        g = 1.0 - pp;
        f -= pp;
        q *= ss - c * pp;
        pp = (f / g).sqrt();
        cc = (c - ss) / g;
        ss = -q / (g.powi(2) * pp) + (cc * pp);
    }

    f = cc;
    cc += ss / pp;
    g = k / pp;
    ss = 2.0 * (ss + f * g);
    pp += g;
    g = em;
    em += k;
    let mut kk: f64 = k;

    let mut i: usize = 0;

    while i < max_iterations {
        if (g - k).abs() < g * errtol {
            break;
        }

        k = 2.0 * kk.sqrt();
        kk = k * em;
        f = cc;
        cc += ss / pp;
        g = kk / pp;
        ss = 2.0 * (ss + f * g);
        pp += g;
        g = em;
        em += k;

        i += 1;
    }

    if i >= max_iterations - 1 {
        panic!("CEL failed to converge!");
    }

    (0.5 * PI * (ss + cc * em) / (em * (em + pp)), i)
}

/// Solve `cel(kc, 1, 1, -1)` and `cel(kc, gamma^2, 1, gamma)` simultaneously
///
/// # Args
/// * `kc`: complementary modulus, in range `[0,1]`
/// * `gamma`: radius ratio for current sheet calculations, in range [-1,1]
/// * `agm_iters`: control the number of AGM iterations in the underlying complete
///   elliptic integral calculation. Setting this value to `8` will produce a result
///   accurate to 1e-12 for all values of kc and gamma. For general purpose use, values
///   lower than `6` are not recommended.
///
/// # Returns
/// Elliptic integrals for both `cel(kc,1,1,-1)` and `cel(kc,gamma^2, 1, gamma)`
#[inline]
pub fn cel_dual(kc: f64, gamma: f64, agm_iters: usize) -> (f64, f64) {
    let mut k = kc.abs();
    let mut kk = k;
    let mut em = 1.0;

    // Lane a:
    // p = 1, c = 1, s = -1
    let mut pp_a = 1.0;
    let mut cc_a: f64; // = 1.0; 
    let mut ss_a: f64; // = -1.0; 

    // Lane b:
    // p = gamma^2, c = 1, s = gamma
    // For cel(kc, p, c, s), if p == 0:
    let (mut pp_b, mut cc_b, mut ss_b) = if gamma == 0.0 {
        (k, 1.0, k)
    } else {
        (gamma.abs(), 1.0, gamma.signum())
    };

    // Pre-loop step, per-lane
    let mut f_a: f64; // = 1.0;         // f_a = cc_a; cc_a = 1.0;
    cc_a = 0.0; // cc_a = 1.0; cc_a = 1.0 + -1.0/1.0 = 0.0;
    let mut g_a = k; // g_a = k / pp_a; pp_a = 1.0; 
    ss_a = -2.0 + 2.0 * k; // ss_a = 2.0 * (ss_a + f_a * g_a); ss_a = -1; f_a = 1.0;
    pp_a += g_a;
    // g_a = 1.0;                      // g_a = em; em = 1.0

    let mut f_b = 1.0; // f_b = cc_b; cc_b = 1.0;
    cc_b += ss_b / pp_b;
    let mut g_b = k / pp_b;
    ss_b = 2.0 * (ss_b + f_b * g_b);
    pp_b += g_b;
    // g_b = em;

    em += k;

    for _ in 0..agm_iters {
        k = 2.0 * kk.sqrt();
        kk = k * em;

        // Lane a
        f_a = cc_a;
        cc_a += ss_a / pp_a;
        g_a = kk / pp_a;
        ss_a = 2.0 * (ss_a + f_a * g_a);
        pp_a += g_a;

        // Lane b
        f_b = cc_b;
        cc_b += ss_b / pp_b;
        g_b = kk / pp_b;
        ss_b = 2.0 * (ss_b + f_b * g_b);
        pp_b += g_b;

        em += k;
    }

    (
        0.5 * PI * (ss_a + cc_a * em) / (em * (em + pp_a)),
        0.5 * PI * (ss_b + cc_b * em) / (em * (em + pp_b)),
    )
}

#[cfg(test)]
mod test {

    use super::*;
    use rand::{
        self,
        distr::{Distribution, Uniform},
    };
    use std::time::Instant;

    // Scan the range of possible inputs (using the call patterns from the current
    // sheet calculation) to determine the maximum number of iterations required
    // for the algorithm to converge. This can be the basis for manually unrolling the
    // AGM iteration loop.
    #[test]
    fn cel_max_iterations() {
        let mut max_iters = 0usize;
        let mut worst_kc = 0.0f64;

        // Sweep kc logarithmically from near-zero to 1
        for i in 0..1_000_000 {
            let kc = 10f64.powf(-12.0 + 12.0 * (i as f64) / 10_000_000.0);

            // Test both call patterns
            let (_, iters_br) = cel(kc, 1.0, 1.0, -1.0, 1e-15, 100);

            // Sweep gamma too
            for g in [-0.99, -0.5, 0.0, 0.5, 0.99] {
                let (_, iters_bz) = cel(kc, g * g, 1.0, g, 1e-15, 100);
                if iters_bz > max_iters {
                    max_iters = iters_bz;
                    worst_kc = kc;
                }
            }
            if iters_br > max_iters {
                max_iters = iters_br;
                worst_kc = kc;
            }
        }
        println!("Max iterations: {max_iters} at kc = {worst_kc:.6e}");
    }

    #[test]
    fn test_cel_dual() {
        let n = 1_000_000;
        const ERRTOL: f64 = 1e-12;
        const N_ITERATIONS: usize = 8;

        let kc_range = Uniform::try_from(0.0..1.0).unwrap();
        let gamma_range = Uniform::try_from(-1.0..1.0).unwrap();
        let mut rng: rand::prelude::ThreadRng = rand::rng();

        let mut kc_vals = vec![0.0; n];
        let mut gamma_vals = vec![0.0; n];
        let mut e_a_expected = vec![0.0; n];
        let mut e_b_expected = vec![0.0; n];
        let mut e_a_dual = vec![0.0; n];
        let mut e_b_dual = vec![0.0; n];
        for i in 0..n {
            kc_vals[i] = kc_range.sample(&mut rng);
            gamma_vals[i] = gamma_range.sample(&mut rng);
        }

        let start = Instant::now();
        for i in 0..n {
            let kc = kc_vals[i];
            let gamma = gamma_vals[i];

            (e_a_expected[i], _) = cel(kc, 1.0, 1.0, -1.0, 1e-12, 10);
            (e_b_expected[i], _) = cel(kc, gamma * gamma, 1.0, gamma, 1e-12, 10);
        }

        let elapsed_expected = start.elapsed().as_secs_f64();

        let start = Instant::now();
        for i in 0..n {
            let kc = kc_vals[i];
            let gamma = gamma_vals[i];

            (e_a_dual[i], e_b_dual[i]) = cel_dual(kc, gamma, N_ITERATIONS);
        }

        let elapsed_dual = start.elapsed().as_secs_f64();

        for i in 0..n {
            let diff_a = (e_a_dual[i] - e_a_expected[i]).abs();
            let diff_b = (e_b_dual[i] - e_b_expected[i]).abs();
            if diff_a > ERRTOL {
                panic!(
                    "Expected {} vs {} mismatch, ({} diff in lane a)",
                    e_a_expected[i], e_a_dual[i], diff_a
                );
            }

            if diff_b > ERRTOL {
                panic!(
                    "Expected {} vs {} mismatch, ({} diff in lane b)",
                    e_b_expected[i], e_b_dual[i], diff_b
                );
            }
        }

        println!(
            "Elapsed expected: {} sec vs elapsed dual: {} sec ({:.3}x speedup)",
            elapsed_expected,
            elapsed_dual,
            elapsed_expected / elapsed_dual
        );
    }
}
