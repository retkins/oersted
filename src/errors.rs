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
    // Array sizes
    LengthMismatch {
        ctx: String,
        name: String,
        expected: usize,
        actual: usize,
    },
    // Oersted only uses arrays with dims up to 3
    ShapeMismatch {
        ctx: String,
        name: String,
        expected: (usize, usize, usize),
        actual: (usize, usize, usize),
    },
    // Solvers
    ImproperOption {
        ctx: String,
        issue: String,
    },
    // General issue to be reported by the caller
    SolverError {
        ctx: String,
        message: String,
    },
    ConvergenceFailure {
        ctx: String,
        it: usize,
        tol: f64,
    },
    TooFewTimepoints {
        ctx: String,
        actual: usize,
    },
}

impl fmt::Display for OerstedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OerstedError::FileOpenError { filename } => {
                write!(f, "could not open file: {}", filename)
            }

            OerstedError::FloatParseError { string } => {
                write!(f, "could not parse {} as a floating point number", string)
            }
            OerstedError::ColNumberChange {
                row,
                expected,
                actual,
            } => write!(
                f,
                "row mismatch at line: {}. Expected: {}; found: {}",
                row, expected, actual
            ),
            OerstedError::LengthMismatch {
                ctx,
                name,
                expected,
                actual,
            } => write!(
                f,
                "In: {}; length mismatch for {}. expected: {}; actual: {}",
                ctx, name, expected, actual
            ),
            OerstedError::ShapeMismatch {
                ctx,
                name,
                expected,
                actual,
            } => write!(
                f,
                "In: {}, length mismatch for {}. expected: ({:?}), actual: ({:?})",
                ctx, name, expected, actual
            ),
            OerstedError::ImproperOption { ctx, issue } => write!(f, "In: {}, {}", ctx, issue),
            OerstedError::SolverError { ctx, message } => write!(f, "In: {}; {}", ctx, message),
            OerstedError::ConvergenceFailure { ctx, it, tol } => write!(
                f,
                "{} failed to converge in {} iterations with {:.6e} residual",
                ctx, it, tol
            ),
            OerstedError::TooFewTimepoints { ctx, actual } => write!(
                f,
                "only {} timepoints specified in {}; needed: >= 2",
                actual, ctx
            ),
        }
    }
}

impl Error for OerstedError {}
