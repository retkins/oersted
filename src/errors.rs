//! Error type for `oersted`  

use std::{error::Error, fmt};

#[derive(Debug)]
pub enum OerstedError {
    // General user input issue
    InvalidInput {
        name: &'static str,
        issue: String,
    },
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
        ctx: &'static str,
        name: String,
        expected: usize,
        actual: usize,
    },
    // Oersted only uses arrays with dims up to 3
    ShapeMismatch {
        ctx: &'static str,
        name: String,
        expected: (usize, usize, usize),
        actual: (usize, usize, usize),
    },
    // Solvers
    // General issue to be reported by the caller
    SolverError {
        ctx: &'static str,
        message: String,
    },
    ConvergenceFailure {
        ctx: &'static str,
        it: usize,
        residual: f64,
    },
}

impl fmt::Display for OerstedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OerstedError::InvalidInput { name, issue } => {
                write!(f, "In: {}; {}", name, issue)
            }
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
                "In: {}; shape mismatch for {}. expected: ({:?}), actual: ({:?})",
                ctx, name, expected, actual
            ),
            OerstedError::SolverError { ctx, message } => write!(f, "In: {}; {}", ctx, message),
            OerstedError::ConvergenceFailure { ctx, it, residual } => write!(
                f,
                "In: {}; failed to converge in {} iterations with {:.6e} residual",
                ctx, it, residual
            ),
        }
    }
}

impl Error for OerstedError {}
