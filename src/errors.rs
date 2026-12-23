//! Error type for `oersted`  
//!
//! WIP: perhaps this should be multiple errors?

use std::{error::Error, fmt};

#[derive(Debug)]
pub enum OerstedError {
    // File I/O
    FileOpenError {
        filename: String,
    },
    FloatParseError {
        string: String,
    },
    ColNumberChange {
        row: usize,
        expected: usize,
        actual: usize,
    },
    // Solvers
    ConvergenceFailure {
        ctx: String,
        it: usize,
        tol: f64,
    },
}

impl fmt::Display for OerstedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OerstedError::FileOpenError { filename } => {
                write!(f, "Could not open file: {}", filename)
            }

            OerstedError::FloatParseError { string } => {
                write!(f, "Could not parse {} as a floating point number.", string)
            }
            OerstedError::ColNumberChange {
                row,
                expected,
                actual,
            } => write!(
                f,
                "Row mismatch at line: {}. Expected: {}; found: {}",
                row, expected, actual
            ),
            OerstedError::ConvergenceFailure { ctx, it, tol } => write!(
                f,
                "{} failed to converge in {} iterations with {:.6e} residual.",
                ctx, it, tol
            ),
        }
    }
}

impl Error for OerstedError {}
