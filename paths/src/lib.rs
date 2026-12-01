//! A leaf crate (std and `dirs` only) so the leaf crates that must not reach
//! `spirivia-config` (library, player) can still share one resolver.
//! `spirivia-config` re-exports both modules.

pub mod paths;
pub mod platform;
