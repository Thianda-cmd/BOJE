//! `cargo everybody` makes dist/BOJE-<version>, one program for every 64-bit PC. The engine is in it four
//! times, compiled for four kinds of processors, and the network once. When the program starts, one.rs
//! takes the best part that the processor can run. At the end every part that can run here is tested.

use std::process::{exit, Command, Stdio};
use std::{env, fs};

/// What `BOJE bench 13` counts, in every part. A change of the search or of the network changes it.
const COUNT: &str = "395161";

/// The parts, the best one first, and what the compiler is told for each. The last one runs everywhere. No names of
/// processors here: `-Ctarget-cpu=znver2` would also ask for things that only AMD has, and Intel would get a lesser part.
const PARTS: [(&str, &str); 4] = [
    ("avx512", "-Ctarget-cpu=x86-64-v4 -Ctarget-feature=+avx512vnni,+avx512vbmi,+avx512vbmi2,+avx512bitalg,+avx512vpopcntdq,+gfni"),
    ("avx2", "-Ctarget-cpu=x86-64-v3"),
    ("sse4", "-Ctarget-cpu=x86-64-v2"),
    ("plain", ""),
];

fn main() {
    // By-products go beside this program, into cargo's folder `target`. Other paths begin in BOJE's folder.
    let work = env::current_exe().unwrap().ancestors().nth(2).unwrap().join("everybody");
    env::set_current_dir(env::var("CARGO_MANIFEST_DIR").expect("please use `cargo everybody`") + "/..").unwrap();
    let system = ask(rustc().args(["--print", "host-tuple"]), "rustc does not answer").trim().to_string();
    // Processors of another kind get the plain part alone.
    let parts = if cfg!(target_arch = "x86_64") { &PARTS[..] } else { &PARTS[PARTS.len() - 1..] };

    let everywhere = needs("");
    let (mut list, mut libraries, mut before) = (String::new(), vec![], usize::MAX);
    for (part, flags) in parts {
        println!("compiling the part {part}");
        let folder = work.join(part);
        let mut c = Command::new(env::var_os("CARGO").unwrap_or("cargo".into()));
        // Without --target the flags would also be used for build.rs, and that has to run on this computer.
        c.args(["build", "--quiet", "--release", "--lib", "--target", &system, "--target-dir"]).arg(&folder);
        // Replaces the flags of .cargo/config.toml. All parts have the same names inside: metadata keeps them apart.
        c.env_remove("CARGO_ENCODED_RUSTFLAGS").env("RUSTFLAGS", format!("{flags} -Cmetadata={part}"));
        // Only the plain part gets the network, the others borrow it.
        if *part == "plain" { c.env_remove("BOJE_STUB") } else { c.env("BOJE_STUB", "1") };
        ask(&mut c, "this part cannot be compiled");
        libraries.push(format!("--extern={part}={}", folder.join(&system).join("release/libboje_core.rlib").display()));
        let more: Vec<_> = needs(flags).into_iter().filter(|x| !everywhere.contains(x)).collect();
        if more.len() > before {
            stop(&format!("nobody would ever get the part {part}: it needs more than the one before it in PARTS"));
        }
        before = more.len();
        list += &format!("part!({part} {}),\n", more.join(" "));
    }

    println!("putting the parts together");
    fs::write(work.join("parts.rs"), format!("[\n{list}]\n")).unwrap();
    let program = work.join("BOJE").with_extension(env::consts::EXE_EXTENSION);
    let mut c = rustc();
    c.args(["everybody/one.rs", "--edition=2021", "-Copt-level=3", "-Clto=fat", "-Ccodegen-units=1"]);
    c.args(["-Cpanic=abort", "-Cstrip=debuginfo", "-o"]).arg(&program).args(libraries);
    if cfg!(windows) {
        c.arg("-Ctarget-feature=+crt-static"); // Microsoft's C runtime goes in too: not every PC has it
    }
    let why = "the parts do not go together. If names collide: every part needs its own -Cmetadata, \
               and only the browser version may export names (web.rs)";
    ask(c.env("BOJE_PARTS", work.join("parts.rs")), why);

    for (part, _) in parts {
        // As others will start it: without a network of our own that BOJE_EVAL may name.
        let out = Command::new(&program).args(["bench", "13"]).env("BOJE_PART", part).env_remove("BOJE_EVAL").output().unwrap();
        let (said, error) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        match out.status.code() {
            Some(0) if said.split(' ').next() == Some(COUNT) => println!("the part {part} counts right"),
            Some(2) => println!("the part {part} is not tested, this processor cannot run it"),
            _ => stop(&format!("the part {part} is wrong. `bench 13` should count {COUNT}, the COUNT in \
                 everybody/src/main.rs, but it says: {said}{error}{}", out.status)),
        }
    }
    let toml = fs::read_to_string("Cargo.toml").unwrap();
    // 20.0.0 is called 20, but 20.0.1 must not be: two different programs need two names.
    let version = toml.split("\nversion = \"").nth(1).unwrap().split('"').next().unwrap().trim_end_matches(".0");
    let file = format!("dist/BOJE-{version}{}", env::consts::EXE_SUFFIX);
    fs::create_dir_all("dist").unwrap();
    let bytes = fs::copy(&program, &file).unwrap_or_else(|e| stop(&format!("{file} cannot be written: {e}")));
    // Whoever gets the program must get these as well, the licences want it.
    for page in ["README.md", "LICENSE", "NOTICE", "DATA.md"] {
        fs::copy(page, format!("dist/{page}")).unwrap();
    }
    println!("{file} is ready, {:.1} MB. Pass on the whole folder.", bytes as f64 / 1e6);
}

/// What a processor must have for these flags, in the compiler's words.
fn needs(flags: &str) -> Vec<String> {
    let mut c = rustc();
    // -1: a nightly compiler shall answer like a stable one. It knows more than one.rs can ask for.
    c.args(["--print", "cfg"]).args(flags.split_whitespace()).env("RUSTC_BOOTSTRAP", "-1");
    let all = ask(&mut c, "rustc does not know these processors");
    all.lines().filter_map(|l| l.strip_prefix("target_feature=")).map(String::from).collect()
}

fn rustc() -> Command {
    Command::new(env::var_os("RUSTC").unwrap_or("rustc".into()))
}

/// What the command answers. If it fails, everything ends here.
fn ask(command: &mut Command, otherwise: &str) -> String {
    match command.stderr(Stdio::inherit()).output() {
        Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout).into_owned(),
        _ => stop(otherwise),
    }
}

fn stop(why: &str) -> ! {
    eprintln!("cargo everybody: {why}");
    exit(1)
}
