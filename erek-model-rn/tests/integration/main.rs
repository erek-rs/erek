//! Consolidated integration test suite for `erek-model-rn`.

#![forbid(unsafe_code)]

pub mod common;

mod metro_and_stack;
#[cfg(feature = "analysis")]
mod rn_bridge_surface;
#[cfg(feature = "taint")]
mod rn_lifecycle_and_channels;
#[cfg(feature = "decompile")]
mod rn_split_decompile;
#[cfg(feature = "taint")]
mod rn_turbomodule_and_webview;
