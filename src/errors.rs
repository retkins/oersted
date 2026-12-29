//! Error type for `oersted`  

use std::{error::Error, fmt};

#[derive(Debug, Clone)]
pub enum OerstedError {
    InvalidInput(String),
    SolverFailure(String),
    FileError(String),
}

impl OerstedError {
    pub fn invalid_input(msg: impl Into<String>) -> Self {
        Self::InvalidInput(msg.into())
    }
    pub fn solver_failure(msg: impl Into<String>) -> Self {
        Self::SolverFailure(msg.into())
    }
    pub fn file_error(msg: impl Into<String>) -> Self {
        Self::FileError(msg.into())
    }
}

impl fmt::Display for OerstedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(msg) | Self::SolverFailure(msg) | Self::FileError(msg) => {
                f.write_str(msg)
            }
        }
    }
}

impl Error for OerstedError {}
