use std::{
    collections::BTreeSet,
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process,
    sync::{
        Arc, Barrier, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use beetle::{BackoffPolicy, Beetle, YieldBackoff};
use crossbeam_utils::Backoff;

const RUN_SCHEMA_VERSION: u32 = 2;
const SENTINEL: u64 = u64::MAX;
const DEFAULT_ITEMS_PER_PRODUCER: u64 = 1_000_000;
const DEFAULT_SCENARIOS: &[&str] = &[
    "1p1c", "4p1c", "1p4c", "4p4c", "8p1c", "8p4c", "8p8c", "1p8c", "4p8c", "16p1c", "1p16c",
    "8p16c", "16p8c", "16p16c", "32p1c", "1p32c", "16p32c", "32p16c", "32p32c", "64p1c", "1p64c",
    "32p64c", "64p32c", "64p64c",
];

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = Args::parse(env::args().skip(1))?;
    if args.help {
        print_usage();
        return Ok(());
    }

    let scenarios = parse_scenarios(args.scenarios.as_deref())?;
    let configs = parse_configs(args.configs.as_deref())?;
    let available_parallelism = args
        .parallelism
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, usize::from));
    if available_parallelism == 0 {
        return Err("--parallelism must be > 0".to_string());
    }
    if args.repeats == 0 {
        return Err("--repeats must be > 0".to_string());
    }
    if args.items_per_producer == 0 {
        return Err("--items-per-producer must be > 0".to_string());
    }

    let mut runnable = Vec::new();
    let mut skipped = Vec::new();
    for scenario in scenarios {
        if !args.allow_oversubscribed && scenario.total_threads() > available_parallelism {
            skipped.push(scenario);
        } else {
            runnable.push(scenario);
        }
    }

    if !skipped.is_empty() {
        let labels = skipped
            .iter()
            .map(|scenario| scenario.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "skipping scenarios above available_parallelism={available_parallelism}: {labels}"
        );
    }

    let jobs = runnable
        .len()
        .checked_mul(configs.len())
        .and_then(|count| count.checked_mul(args.repeats))
        .ok_or_else(|| "job count overflow".to_string())?;
    println!(
        "bench_matrix: {} scenario(s), {} config(s), {} repeat(s), {} job(s), items_per_producer={}, parallelism={}",
        runnable.len(),
        configs.len(),
        args.repeats,
        jobs,
        args.items_per_producer,
        available_parallelism
    );

    if args.dry_run {
        for config in &configs {
            println!("config: {}", config.label());
        }
        return Ok(());
    }

    let run_id = now_unix_nanos();
    for repeat_index in 1..=args.repeats {
        for scenario in &runnable {
            let mut records = Vec::with_capacity(configs.len());
            for config in &configs {
                println!(
                    "start {} scenario={} repeat={} threads={}",
                    config.label(),
                    scenario.name,
                    repeat_index,
                    scenario.total_threads()
                );
                let record = run_config(config, scenario, args.items_per_producer);
                if record.consumed_items != record.total_items {
                    eprintln!(
                        "warning: {} {} consumed count mismatch: expected {}, got {}",
                        config.label(),
                        scenario.name,
                        record.total_items,
                        record.consumed_items
                    );
                }
                println!(
                    "done {} scenario={} repeat={} ops_per_sec={:.3}",
                    config.label(),
                    scenario.name,
                    repeat_index,
                    record.ops_per_sec
                );
                records.push(record);
            }

            let output = OutputFile {
                meta: OutputMeta {
                    timestamp_unix_ms: now_unix_ms(),
                    machine_label: args.machine_label.clone(),
                    scenario: scenario.name.clone(),
                    producers: scenario.producers,
                    consumers: scenario.consumers,
                    repeat_index,
                    available_parallelism,
                },
                results: records,
            };
            let path = output_path(
                &args.runs_dir,
                &args.machine_label,
                &scenario.name,
                run_id,
                repeat_index,
            );
            write_output_file(&path, &output)?;
            println!("wrote {}", path.display());
        }
    }

    Ok(())
}

#[derive(Clone, Debug)]
struct Args {
    machine_label: String,
    runs_dir: PathBuf,
    scenarios: Option<String>,
    configs: Option<String>,
    items_per_producer: u64,
    repeats: usize,
    parallelism: Option<usize>,
    allow_oversubscribed: bool,
    dry_run: bool,
    help: bool,
}

impl Args {
    fn parse<I>(mut raw: I) -> Result<Self, String>
    where
        I: Iterator<Item = String>,
    {
        let mut args = Self {
            machine_label: "local".to_string(),
            runs_dir: PathBuf::from("bench_results/runs"),
            scenarios: None,
            configs: None,
            items_per_producer: DEFAULT_ITEMS_PER_PRODUCER,
            repeats: 1,
            parallelism: None,
            allow_oversubscribed: false,
            dry_run: false,
            help: false,
        };

        while let Some(arg) = raw.next() {
            match arg.as_str() {
                "-h" | "--help" => args.help = true,
                "--machine-label" => args.machine_label = next_value(&mut raw, &arg)?,
                "--runs-dir" => args.runs_dir = PathBuf::from(next_value(&mut raw, &arg)?),
                "--scenarios" => args.scenarios = Some(next_value(&mut raw, &arg)?),
                "--configs" => args.configs = Some(next_value(&mut raw, &arg)?),
                "--items-per-producer" => {
                    args.items_per_producer = parse_value(&next_value(&mut raw, &arg)?, &arg)?
                }
                "--repeats" => args.repeats = parse_value(&next_value(&mut raw, &arg)?, &arg)?,
                "--parallelism" => {
                    args.parallelism = Some(parse_value(&next_value(&mut raw, &arg)?, &arg)?)
                }
                "--allow-oversubscribed" => args.allow_oversubscribed = true,
                "--dry-run" => args.dry_run = true,
                value if value.starts_with("--machine-label=") => {
                    args.machine_label = split_arg_value(value)?
                }
                value if value.starts_with("--runs-dir=") => {
                    args.runs_dir = PathBuf::from(split_arg_value(value)?)
                }
                value if value.starts_with("--scenarios=") => {
                    args.scenarios = Some(split_arg_value(value)?)
                }
                value if value.starts_with("--configs=") => {
                    args.configs = Some(split_arg_value(value)?)
                }
                value if value.starts_with("--items-per-producer=") => {
                    let flag_value = split_arg_value(value)?;
                    args.items_per_producer = parse_value(&flag_value, "--items-per-producer")?;
                }
                value if value.starts_with("--repeats=") => {
                    let flag_value = split_arg_value(value)?;
                    args.repeats = parse_value(&flag_value, "--repeats")?;
                }
                value if value.starts_with("--parallelism=") => {
                    let flag_value = split_arg_value(value)?;
                    args.parallelism = Some(parse_value(&flag_value, "--parallelism")?);
                }
                _ => return Err(format!("unknown argument: {arg}")),
            }
        }

        if args.machine_label.trim().is_empty() {
            return Err("--machine-label must not be empty".to_string());
        }

        Ok(args)
    }
}

fn next_value<I>(raw: &mut I, flag: &str) -> Result<String, String>
where
    I: Iterator<Item = String>,
{
    raw.next()
        .ok_or_else(|| format!("{flag} requires a value"))
        .and_then(|value| {
            if value.starts_with('-') {
                Err(format!("{flag} requires a value"))
            } else {
                Ok(value)
            }
        })
}

fn split_arg_value(arg: &str) -> Result<String, String> {
    arg.split_once('=')
        .map(|(_, value)| value.to_string())
        .ok_or_else(|| format!("expected --flag=value form for {arg}"))
}

fn parse_value<T>(raw: &str, flag: &str) -> Result<T, String>
where
    T: std::str::FromStr,
{
    raw.parse::<T>()
        .map_err(|_| format!("invalid value for {flag}: {raw}"))
}

#[derive(Clone, Debug)]
struct Scenario {
    name: String,
    producers: usize,
    consumers: usize,
}

impl Scenario {
    fn new(producers: usize, consumers: usize) -> Self {
        Self {
            name: format!("{producers}p{consumers}c"),
            producers,
            consumers,
        }
    }

    fn total_threads(&self) -> usize {
        self.producers
            .checked_add(self.consumers)
            .expect("scenario thread count overflow")
    }
}

fn parse_scenarios(raw: Option<&str>) -> Result<Vec<Scenario>, String> {
    let tokens = raw.map(csv_tokens).unwrap_or_else(|| {
        DEFAULT_SCENARIOS
            .iter()
            .map(|value| value.to_string())
            .collect()
    });
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for token in tokens {
        let scenario =
            parse_scenario_token(&token).ok_or_else(|| format!("invalid scenario: {token}"))?;
        if seen.insert(scenario.name.clone()) {
            out.push(scenario);
        }
    }
    Ok(out)
}

fn parse_scenario_token(input: &str) -> Option<Scenario> {
    let token = input.trim().to_ascii_lowercase();
    let (producer_part, rest) = token.split_once('p')?;
    let consumer_part = rest.strip_suffix('c')?;
    if producer_part.is_empty() || consumer_part.is_empty() {
        return None;
    }
    if producer_part.starts_with('0') || consumer_part.starts_with('0') {
        return None;
    }
    if !producer_part.chars().all(|ch| ch.is_ascii_digit())
        || !consumer_part.chars().all(|ch| ch.is_ascii_digit())
    {
        return None;
    }
    let producers = producer_part.parse::<usize>().ok()?;
    let consumers = consumer_part.parse::<usize>().ok()?;
    if producers == 0 || consumers == 0 {
        return None;
    }
    Some(Scenario::new(producers, consumers))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum BackoffKind {
    Crossbeam,
    Yield,
}

impl BackoffKind {
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "crossbeam" | "cb" => Some(Self::Crossbeam),
            "yield" | "y" => Some(Self::Yield),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Crossbeam => "crossbeam",
            Self::Yield => "yield",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct BenchConfig {
    block_size: usize,
    num_blocks: usize,
    backoff: BackoffKind,
}

impl BenchConfig {
    fn label(&self) -> String {
        format!(
            "beetle_b{}_n{}_{}",
            self.block_size,
            self.num_blocks,
            self.backoff.name()
        )
    }
}

fn parse_configs(raw: Option<&str>) -> Result<Vec<BenchConfig>, String> {
    let Some(raw) = raw else {
        return Ok(config_preset_balanced());
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "balanced" => return Ok(config_preset_balanced()),
        "smoke" => return Ok(config_preset_smoke()),
        "full" => return Ok(config_preset_full()),
        _ => {}
    }

    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for token in csv_tokens(raw) {
        let config = parse_config_token(&token)?;
        validate_config(&config)?;
        if seen.insert(config.clone()) {
            out.push(config);
        }
    }
    if out.is_empty() {
        return Err("at least one config is required".to_string());
    }
    Ok(out)
}

fn parse_config_token(token: &str) -> Result<BenchConfig, String> {
    let (shape, backoff) = token
        .split_once(':')
        .ok_or_else(|| format!("invalid config '{token}', expected BLOCKxNUM_BLOCKS:BACKOFF"))?;
    let (block_size, num_blocks) = shape
        .split_once('x')
        .ok_or_else(|| format!("invalid config '{token}', expected BLOCKxNUM_BLOCKS:BACKOFF"))?;
    let block_size = block_size
        .trim()
        .parse::<usize>()
        .map_err(|_| format!("invalid block size in config '{token}'"))?;
    let num_blocks = num_blocks
        .trim()
        .parse::<usize>()
        .map_err(|_| format!("invalid num_blocks in config '{token}'"))?;
    let backoff = BackoffKind::parse(backoff)
        .ok_or_else(|| format!("invalid backoff in config '{token}'"))?;
    Ok(BenchConfig {
        block_size,
        num_blocks,
        backoff,
    })
}

fn validate_config(config: &BenchConfig) -> Result<(), String> {
    if !config.block_size.is_power_of_two() {
        return Err(format!(
            "block_size must be a power of two: {}",
            config.block_size
        ));
    }
    if !config.num_blocks.is_power_of_two() {
        return Err(format!(
            "num_blocks must be a power of two: {}",
            config.num_blocks
        ));
    }
    let _ = config
        .block_size
        .checked_mul(config.num_blocks)
        .ok_or_else(|| format!("capacity overflow in config {}", config.label()))?;
    Ok(())
}

fn config_preset_smoke() -> Vec<BenchConfig> {
    build_config_grid(&[64], &[16], &[BackoffKind::Crossbeam, BackoffKind::Yield])
}

fn config_preset_balanced() -> Vec<BenchConfig> {
    build_capacity_grid(
        &[1, 8, 64, 256, 1024],
        &[1024, 16_384],
        &[BackoffKind::Crossbeam, BackoffKind::Yield],
    )
}

fn config_preset_full() -> Vec<BenchConfig> {
    build_capacity_grid(
        &[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024],
        &[1024, 16_384, 262_144],
        &[BackoffKind::Crossbeam, BackoffKind::Yield],
    )
}

fn build_capacity_grid(
    block_sizes: &[usize],
    capacities: &[usize],
    backoffs: &[BackoffKind],
) -> Vec<BenchConfig> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for &block_size in block_sizes {
        for &capacity in capacities {
            if capacity < block_size || capacity % block_size != 0 {
                continue;
            }
            let num_blocks = capacity / block_size;
            for &backoff in backoffs {
                let config = BenchConfig {
                    block_size,
                    num_blocks,
                    backoff,
                };
                validate_config(&config).expect("preset config is valid");
                if seen.insert(config.clone()) {
                    out.push(config);
                }
            }
        }
    }
    out
}

fn build_config_grid(
    block_sizes: &[usize],
    num_blocks_values: &[usize],
    backoffs: &[BackoffKind],
) -> Vec<BenchConfig> {
    let mut out = Vec::new();
    for &block_size in block_sizes {
        for &num_blocks in num_blocks_values {
            for &backoff in backoffs {
                let config = BenchConfig {
                    block_size,
                    num_blocks,
                    backoff,
                };
                validate_config(&config).expect("preset config is valid");
                out.push(config);
            }
        }
    }
    out
}

#[derive(Clone, Debug)]
struct BenchRecord {
    queue: String,
    items_per_producer: u64,
    total_items: u64,
    consumed_items: u64,
    elapsed_ns: u64,
    ops_per_sec: f64,
    push_elapsed_ns: u64,
    pop_elapsed_ns: u64,
}

fn run_config(config: &BenchConfig, scenario: &Scenario, items_per_producer: u64) -> BenchRecord {
    match config.backoff {
        BackoffKind::Crossbeam => {
            let queue = Arc::new(Beetle::<u64, Backoff>::new(
                config.block_size,
                config.num_blocks,
            ));
            bench_throughput(queue, config.label(), scenario, items_per_producer)
        }
        BackoffKind::Yield => {
            let queue = Arc::new(Beetle::<u64, YieldBackoff>::new(
                config.block_size,
                config.num_blocks,
            ));
            bench_throughput(queue, config.label(), scenario, items_per_producer)
        }
    }
}

fn bench_throughput<B>(
    queue: Arc<Beetle<'static, u64, B>>,
    queue_label: String,
    scenario: &Scenario,
    items_per_producer: u64,
) -> BenchRecord
where
    B: BackoffPolicy + Send + 'static,
{
    let total_items = items_per_producer
        .checked_mul(scenario.producers as u64)
        .expect("item count overflow");
    let total_threads = scenario.total_threads();
    let ready = Arc::new(Barrier::new(total_threads + 1));
    let start_gate = Arc::new(Barrier::new(total_threads + 1));
    let start = Arc::new(OnceLock::new());
    let producer_max = Arc::new(AtomicU64::new(0));
    let consumer_max = Arc::new(AtomicU64::new(0));
    let consumed_total = Arc::new(AtomicU64::new(0));

    let mut producer_handles = Vec::with_capacity(scenario.producers);
    for producer_id in 0..scenario.producers {
        let queue = queue.clone();
        let ready = ready.clone();
        let start_gate = start_gate.clone();
        let start = start.clone();
        let producer_max = producer_max.clone();
        producer_handles.push(thread::spawn(move || {
            ready.wait();
            start_gate.wait();
            let start: Instant = *start.get().expect("start set");
            let base = (producer_id as u64)
                .checked_mul(items_per_producer)
                .expect("item count overflow");
            for offset in 0..items_per_producer {
                queue.busy_wait_push(base.checked_add(offset).expect("item count overflow"));
            }
            producer_max.fetch_max(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }));
    }

    let mut consumer_handles = Vec::with_capacity(scenario.consumers);
    for _ in 0..scenario.consumers {
        let queue = queue.clone();
        let ready = ready.clone();
        let start_gate = start_gate.clone();
        let start = start.clone();
        let consumer_max = consumer_max.clone();
        let consumed_total = consumed_total.clone();
        consumer_handles.push(thread::spawn(move || {
            let backoff = B::new();
            ready.wait();
            start_gate.wait();
            let start: Instant = *start.get().expect("start set");
            loop {
                match queue.pop() {
                    Some(SENTINEL) => break,
                    Some(_) => {
                        consumed_total.fetch_add(1, Ordering::Relaxed);
                    }
                    None => backoff.snooze(),
                }
            }
            consumer_max.fetch_max(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }));
    }

    ready.wait();
    start.set(Instant::now()).ok();
    start_gate.wait();

    for handle in producer_handles {
        handle.join().expect("producer thread panicked");
    }
    for _ in 0..scenario.consumers {
        queue.busy_wait_push(SENTINEL);
    }
    for handle in consumer_handles {
        handle.join().expect("consumer thread panicked");
    }

    let elapsed_ns = start.get().expect("start set").elapsed().as_nanos() as u64;
    let consumed_items = consumed_total.load(Ordering::Relaxed);
    let ops_per_sec = if elapsed_ns == 0 || consumed_items == 0 {
        0.0
    } else {
        consumed_items as f64 / (elapsed_ns as f64 / 1_000_000_000.0)
    };

    BenchRecord {
        queue: queue_label,
        items_per_producer,
        total_items,
        consumed_items,
        elapsed_ns,
        ops_per_sec,
        push_elapsed_ns: producer_max.load(Ordering::Relaxed),
        pop_elapsed_ns: consumer_max.load(Ordering::Relaxed),
    }
}

struct OutputMeta {
    timestamp_unix_ms: u128,
    machine_label: String,
    scenario: String,
    producers: usize,
    consumers: usize,
    repeat_index: usize,
    available_parallelism: usize,
}

struct OutputFile {
    meta: OutputMeta,
    results: Vec<BenchRecord>,
}

fn write_output_file(path: &Path, output: &OutputFile) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|err| format!("failed to create output dir {}: {err}", parent.display()))?;
    }

    let json = output_to_json(output);
    let tmp_path = path.with_extension("json.tmp");
    {
        let mut file = fs::File::create(&tmp_path)
            .map_err(|err| format!("failed to create {}: {err}", tmp_path.display()))?;
        file.write_all(json.as_bytes())
            .map_err(|err| format!("failed to write {}: {err}", tmp_path.display()))?;
        file.sync_all()
            .map_err(|err| format!("failed to sync {}: {err}", tmp_path.display()))?;
    }
    fs::rename(&tmp_path, path)
        .map_err(|err| format!("failed to publish {}: {err}", path.display()))
}

fn output_to_json(output: &OutputFile) -> String {
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"schema_version\": {RUN_SCHEMA_VERSION},\n"));
    json.push_str("  \"meta\": {\n");
    json.push_str(&format!(
        "    \"timestamp_unix_ms\": {},\n",
        output.meta.timestamp_unix_ms
    ));
    json.push_str(&format!(
        "    \"machine_label\": \"{}\",\n",
        json_escape(&output.meta.machine_label)
    ));
    json.push_str(&format!(
        "    \"scenario\": \"{}\",\n",
        json_escape(&output.meta.scenario)
    ));
    json.push_str(&format!("    \"producers\": {},\n", output.meta.producers));
    json.push_str(&format!("    \"consumers\": {},\n", output.meta.consumers));
    json.push_str(&format!(
        "    \"repeat_index\": {},\n",
        output.meta.repeat_index
    ));
    json.push_str(&format!(
        "    \"available_parallelism\": {}\n",
        output.meta.available_parallelism
    ));
    json.push_str("  },\n");
    json.push_str("  \"results\": [\n");
    for (index, record) in output.results.iter().enumerate() {
        json.push_str("    {\n");
        json.push_str(&format!(
            "      \"queue\": \"{}\",\n",
            json_escape(&record.queue)
        ));
        json.push_str("      \"mode\": \"throughput\",\n");
        json.push_str(&format!(
            "      \"items_per_producer\": {},\n",
            record.items_per_producer
        ));
        json.push_str(&format!("      \"total_items\": {},\n", record.total_items));
        json.push_str(&format!(
            "      \"consumed_items\": {},\n",
            record.consumed_items
        ));
        json.push_str(&format!("      \"elapsed_ns\": {},\n", record.elapsed_ns));
        json.push_str(&format!(
            "      \"ops_per_sec\": {:.6},\n",
            record.ops_per_sec
        ));
        json.push_str(&format!(
            "      \"push_elapsed_ns\": {},\n",
            record.push_elapsed_ns
        ));
        json.push_str(&format!(
            "      \"pop_elapsed_ns\": {}\n",
            record.pop_elapsed_ns
        ));
        if index + 1 == output.results.len() {
            json.push_str("    }\n");
        } else {
            json.push_str("    },\n");
        }
    }
    json.push_str("  ]\n");
    json.push_str("}\n");
    json
}

fn output_path(
    runs_dir: &Path,
    machine_label: &str,
    scenario: &str,
    run_id: u128,
    repeat_index: usize,
) -> PathBuf {
    runs_dir
        .join(sanitize_name(machine_label))
        .join(sanitize_name(scenario))
        .join("beetle")
        .join(format!("{run_id}_r{repeat_index}.json"))
}

fn csv_tokens(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn sanitize_name(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "unnamed".to_string()
    } else {
        trimmed.to_string()
    }
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            value if value.is_control() => {
                out.push_str(&format!("\\u{:04x}", value as u32));
            }
            value => out.push(value),
        }
    }
    out
}

fn now_unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before UNIX_EPOCH")
        .as_millis()
}

fn now_unix_nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before UNIX_EPOCH")
        .as_nanos()
}

fn print_usage() {
    println!(
        "Beetle benchmark matrix\n\
\n\
Usage:\n\
  cargo run --release --bin bench_matrix -- [options]\n\
\n\
Options:\n\
  --machine-label LABEL          Machine label written to output metadata (default: local)\n\
  --runs-dir PATH                Output runs directory (default: bench_results/runs)\n\
  --scenarios LIST               Comma list like 1p1c,4p4c (default: UBQ scenario set)\n\
  --configs PRESET|LIST          smoke, balanced, full, or BLOCKxNUM_BLOCKS:BACKOFF list\n\
  --items-per-producer N         Items each producer sends (default: 1000000)\n\
  --repeats N                    Repeat count (default: 1)\n\
  --parallelism N                Thread budget used to skip oversubscribed scenarios\n\
  --allow-oversubscribed         Run scenarios even when producers+consumers exceeds budget\n\
  --dry-run                      Print the plan without running benchmarks\n\
\n\
Config examples:\n\
  --configs smoke\n\
  --configs balanced\n\
  --configs 64x256:crossbeam,64x256:yield,256x64:crossbeam\n\
\n\
The output JSON is compatible with ../UBQ/scripts/plot_bench.py schema_version=2."
    );
}
