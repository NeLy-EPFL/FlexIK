//! Prints the core library's `log` warnings to stderr. C++ has no standard
//! logging facade to forward them to.

use log::{Level, LevelFilter, Log, Metadata, Record};

struct StderrLogger;

impl Log for StderrLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= Level::Warn
    }

    fn log(&self, record: &Record) {
        if self.enabled(record.metadata()) {
            eprintln!("[flexik] {}: {}", record.level(), record.args());
        }
    }

    fn flush(&self) {}
}

/// Installs the logger. Only the first call has an effect. Called by the solver
/// constructors, since that's where the core library's warnings come from.
pub(crate) fn init() {
    if log::set_logger(&StderrLogger).is_ok() {
        log::set_max_level(LevelFilter::Warn);
    }
}
